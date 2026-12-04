/*
 * Copyright (C) 2015, Nils Moehrle
 * TU Darmstadt - Graphics, Capture and Massively Parallel Computing
 * All rights reserved.
 *
 * This software may be modified and distributed under the terms
 * of the BSD 3-Clause license. See the LICENSE.txt file for details.
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <cstdint>
#include <tbb/task_arena.h>
#include <omp.h>

#include <util/timer.h>
#include <util/system.h>
#include <util/file_system.h>
#include <mve/mesh_io_ply.h>

#include "tex/util.h"
#include "tex/timer.h"
#include "tex/debug.h"
#include "tex/texturing.h"
#include "tex/progress_counter.h"
#include "tex/step_timer.h"

#include "arguments.h"

int main(int argc, char **argv) {
    util::system::print_build_timestamp(argv[0]);
    util::system::register_segfault_handler();

    Timer timer;
    util::WallTimer wtimer;
    tex::StepTimer step_timer;

    Arguments conf;
    try {
        conf = parse_args(argc, argv);
    } catch (std::invalid_argument & ia) {
        std::cerr << ia.what() << std::endl;
        std::exit(EXIT_FAILURE);
    }

    std::string const out_dir = util::fs::dirname(conf.out_prefix);

    if (!util::fs::dir_exists(out_dir.c_str())) {
        std::cerr << "Destination directory does not exist!" << std::endl;
        std::exit(EXIT_FAILURE);
    }

    std::string const tmp_dir = util::fs::join_path(out_dir, "tmp");
    if (!util::fs::dir_exists(tmp_dir.c_str())) {
        util::fs::mkdir(tmp_dir.c_str());
    } else {
        std::cout << "Careful! Temporary directory \"tmp\" exists within the destination directory." << std::endl;
    }

    // Set the number of threads to use.
    tbb::task_arena arena(conf.num_threads > 0 ? conf.num_threads : tbb::this_task_arena::max_concurrency());
    if (conf.num_threads > 0) {
        omp_set_dynamic(0);
        omp_set_num_threads(conf.num_threads);
    }

    std::cout << "Load and prepare mesh: " << std::endl;
    mve::TriangleMesh::Ptr mesh;
    try {
        mesh = mve::geom::load_ply_mesh(conf.in_mesh);
    } catch (std::exception& e) {
        std::cerr << "\tCould not load mesh: " << e.what() << std::endl;
        std::exit(EXIT_FAILURE);
    }

    std::cout << "Generating texture views: " << std::endl;
    tex::TextureViews texture_views;
    mve::ImageType type = tex::generate_texture_views(conf.in_scene, &texture_views, tmp_dir);
    step_timer.step("mesh and views loaded");

    /* PATCH8: faces under wires cut smaller first (needs the views' names to read the wire masks); prepare_mesh then
     * computes the normals and vertex infos of the mesh as it is from here on. */
    if (!conf.settings.masked_ground_file.empty() && conf.settings.wire_split_min_edge > 0.0f) {
        std::cout << "Splitting faces under wires: " << std::endl;
        tex::split_wire_faces(mesh, texture_views, conf.settings);
        step_timer.step("[PATCH8] faces under wires split");
    }
    mve::MeshInfo mesh_info(mesh);
    tex::prepare_mesh(&mesh_info, mesh);
    step_timer.step("mesh prepared");

    write_string_to_file(conf.out_prefix + ".conf", conf.to_string());
    timer.measure("Loading");

    std::size_t const num_faces = mesh->get_faces().size() / 3;

    std::cout << "Building adjacency graph: " << std::endl;
    tex::Graph graph(num_faces);
    tex::build_adjacency_graph(mesh, mesh_info, &graph);
    step_timer.step("adjacency graph");

    if (conf.labeling_file.empty()) {
        std::cout << "View selection:" << std::endl;
        util::WallTimer rwtimer;

        tex::DataCosts data_costs(num_faces, texture_views.size());
        float quality_percentile = 0.0f;
        tex::HiddenHighViews hidden_high_views;
        if (conf.data_cost_file.empty()) {
            tex::calculate_data_costs(mesh, &texture_views, conf.settings, &data_costs, &quality_percentile, &hidden_high_views);

            if (conf.write_intermediate_results) {
                std::cout << "\tWriting data cost file... " << std::flush;
                tex::DataCosts::save_to_file(data_costs, conf.out_prefix + "_data_costs.spt");
                std::cout << "done." << std::endl;
            }
        } else {
            std::cout << "\tLoading data cost file... " << std::flush;
            try {
                tex::DataCosts::load_from_file(conf.data_cost_file, &data_costs);
            } catch (util::FileException e) {
                std::cout << "failed!" << std::endl;
                std::cerr << e.what() << std::endl;
                std::exit(EXIT_FAILURE);
            }
            std::cout << "done." << std::endl;
        }
        timer.measure("Calculating data costs");
        step_timer.step("data costs, all together");

        try {
            tex::view_selection(data_costs, &graph, conf.settings);
        } catch (std::runtime_error& e) {
            std::cerr << "\tOptimization failed: " << e.what() << std::endl;
            std::exit(EXIT_FAILURE);
        }
        timer.measure("Running MRF optimization");
        std::cout << "\tTook: " << rwtimer.get_elapsed_sec() << "s" << std::endl;
        step_timer.step("view selection, all together");

        /* PATCH19: how many faces the chosen views paint although the mesh hides the face in them (with and without
         * PATCH19, to compare): in nadir mode such a view has a cost above 1 - 1 / quality_percentile (its quality is
         * below 1), a view that sees the face one at most that (see drop_hidden_views) */
        if (conf.settings.nadir_mode && conf.settings.geometric_visibility_test && quality_percentile > 0.0f) {
            float const seen_limit = 1.0f - std::min(1.0f, 1.0f / quality_percentile);
            std::size_t painted = 0, painted_hidden = 0;
            for (std::size_t i = 0; i < num_faces; ++i) {
                std::size_t const label = graph.get_label(i);
                if (label == 0) continue;
                painted += 1;
                for (auto const & entry : data_costs.col(static_cast<std::uint32_t>(i))) {
                    if (entry.first + 1 != label) continue;
                    if (entry.second > seen_limit) painted_hidden += 1;
                    break;
                }
            }
            /* v2: of those, the faces painted from a view in which something well above them hides them (a roof on a road) */
            std::size_t painted_high = 0;
            for (auto const & entry : hidden_high_views) {
                std::size_t const label = graph.get_label(entry.first);
                if (label == 0) continue;
                for (std::uint16_t view : entry.second)
                    if (static_cast<std::size_t>(view) + 1 == label) { painted_high += 1; break; }
            }
            std::cout << "\t[PATCH19] " << painted_hidden << " of " << painted
                << " faces are painted from a view in which the mesh hides them, " << painted_high
                << " of them blocked " << conf.settings.hidden_min_height << " m or more above them"
                << (conf.settings.patch19 ? "" : " (PATCH19 off)") << std::endl;
        }

        /* Write labeling to file. */
        if (conf.write_intermediate_results || conf.write_labeling) {
            std::vector<std::size_t> labeling(graph.num_nodes());
            for (std::size_t i = 0; i < graph.num_nodes(); ++i) {
                labeling[i] = graph.get_label(i);
            }
            vector_to_file(conf.out_prefix + "_labeling.vec", labeling);
        }
        /* PATCH10: label k is view k - 1 (0 = none); the views' images, one per line, and every face's triangle (x, y of its
         * three corners, float32) with its label (uint32) after the magic HAMLAB01 and the face count (int64), so that ODX can
         * map which photo painted where (prepare_mesh may have removed faces, so the mesh file's face order does not do). */
        if (conf.write_labeling) {
            std::ofstream views_out((conf.out_prefix + "_labeling_views.txt").c_str());
            for (std::size_t j = 0; j < texture_views.size(); ++j)
                views_out << texture_views[j].get_image_file() << "\n";

            std::vector<unsigned int> const & mesh_faces = mesh->get_faces();
            std::vector<math::Vec3f> const & mesh_vertices = mesh->get_vertices();
            std::ofstream faces_out((conf.out_prefix + "_labeling_faces.bin").c_str(), std::ios::binary);
            std::int64_t const num_written = static_cast<std::int64_t>(graph.num_nodes());
            faces_out.write("HAMLAB01", 8);
            faces_out.write(reinterpret_cast<char const *>(&num_written), sizeof(num_written));
            for (std::size_t i = 0; i < graph.num_nodes(); ++i) {
                float xy[6];
                for (int c = 0; c < 3; ++c) {
                    math::Vec3f const & v = mesh_vertices[mesh_faces[i * 3 + c]];
                    xy[c * 2] = v[0];
                    xy[c * 2 + 1] = v[1];
                }
                std::uint32_t const label = static_cast<std::uint32_t>(graph.get_label(i));
                faces_out.write(reinterpret_cast<char const *>(xy), sizeof(xy));
                faces_out.write(reinterpret_cast<char const *>(&label), sizeof(label));
            }
        }
        if (conf.write_intermediate_results || conf.write_labeling) step_timer.step("labeling written");
    } else {
        std::cout << "Loading labeling from file... " << std::flush;

        /* Load labeling from file. */
        std::vector<std::size_t> labeling = vector_from_file<std::size_t>(conf.labeling_file);
        if (labeling.size() != graph.num_nodes()) {
            std::cerr << "Wrong labeling file for this mesh/scene combination... aborting!" << std::endl;
            std::exit(EXIT_FAILURE);
        }

        /* Transfer labeling to graph. */
        for (std::size_t i = 0; i < labeling.size(); ++i) {
            const std::size_t label = labeling[i];
            if (label > texture_views.size()){
                std::cerr << "Wrong labeling file for this mesh/scene combination... aborting!" << std::endl;
                std::exit(EXIT_FAILURE);
            }
            graph.set_label(i, label);
        }

        std::cout << "done." << std::endl;
    }

    tex::TextureAtlases texture_atlases;
    {
        /* Create texture patches and adjust them. */
        tex::TexturePatches texture_patches;
        tex::VertexProjectionInfos vertex_projection_infos;
        std::cout << "Generating texture patches:" << std::endl;
        tex::generate_texture_patches(graph, mesh, mesh_info, &texture_views,
            conf.settings, &vertex_projection_infos, &texture_patches);
        /* PATCH18: how many patches are packed now, what their pixels take, and what they would take as float */
        auto patch18_report = [&](char const * when) {
            std::size_t compact = 0, pixels = 0, held = 0;
            for (TexturePatch::ConstPtr texture_patch : texture_patches) {
                if (texture_patch->get_packed_image() != NULL) compact += 1;
                pixels += static_cast<std::size_t>(texture_patch->get_width()) * texture_patch->get_height();
                held += texture_patch->pixel_bytes();
            }
            double const gib = 1024.0 * 1024.0 * 1024.0;
            char sizes[96];
            if (conf.settings.patch18) {
                std::snprintf(sizes, sizeof(sizes), "%.2f GiB (all float: %.2f GiB)", held / gib, pixels * 12.0 / gib);
                std::cout << "\t[PATCH18] " << when << ": " << compact << " of " << texture_patches.size()
                    << " texture patches packed (16-bit); " << pixels / 1000000 << " million pixels take " << sizes << std::endl;
                /* the patches that could not be packed after a colour adjustment, and why */
                std::size_t refused = 0, refused_pixels = 0, below = 0, above = 0, nan = 0, with_nan = 0;
                std::size_t in_face = 0, in_ring = 0, elsewhere = 0;
                float lowest = 0.0f, highest = 0.0f, lowest_in_face = 0.0f, highest_in_face = 0.0f;
                bool any = false, any_in_face = false;
                for (TexturePatch::ConstPtr texture_patch : texture_patches) {
                    PackRefusal const & r = texture_patch->get_pack_refusal();
                    if (!texture_patch->keeps_packed() || texture_patch->get_packed_image() != NULL || !r.refused()) continue;
                    refused += 1;
                    refused_pixels += static_cast<std::size_t>(texture_patch->get_width()) * texture_patch->get_height();
                    below += r.below; above += r.above; nan += r.not_a_number;
                    if (r.not_a_number > 0) with_nan += 1;
                    if (!any) { lowest = r.lowest; highest = r.highest; any = true; }
                    lowest = std::min(lowest, r.lowest); highest = std::max(highest, r.highest);
                    in_face += r.in_face; in_ring += r.in_ring; elsewhere += r.elsewhere;
                    if (r.number_in_face) {
                        if (!any_in_face) { lowest_in_face = r.lowest_in_face; highest_in_face = r.highest_in_face; any_in_face = true; }
                        lowest_in_face = std::min(lowest_in_face, r.lowest_in_face);
                        highest_in_face = std::max(highest_in_face, r.highest_in_face);
                    }
                }
                if (refused > 0) {
                    char why[256];
                    std::snprintf(why, sizeof(why), "%zu values below -0.5, %zu above 1.5, %zu not a number (in %zu of them); values from %.3f to %.3f",
                        below, above, nan, with_nan, lowest, highest);
                    std::cout << "\t[PATCH18] " << when << ": " << refused << " patches left float (" << refused_pixels / 1000000
                        << " million pixels): " << why << std::endl;
                    /* where those values lie: inside a face they reach the map (clipped to black or white in the atlas);
                     * in the ring of one pixel around the faces or elsewhere they do not (local seam leveling makes the
                     * ring invalid) */
                    char where[256];
                    if (in_face > 0)
                        std::snprintf(where, sizeof(where), "%zu inside a face (numbers from %.3f to %.3f), %zu in the ring of one pixel around the faces, %zu elsewhere",
                            in_face, lowest_in_face, highest_in_face, in_ring, elsewhere);
                    else
                        std::snprintf(where, sizeof(where), "none inside a face, %zu in the ring of one pixel around the faces, %zu elsewhere",
                            in_ring, elsewhere);
                    std::cout << "\t[PATCH18] " << when << ": where those values lie: " << where << std::endl;
                }
                /* v3: the values outside the range outside the faces, clamped into it in the patches that were packed */
                std::size_t clamped = 0, with_clamped = 0;
                for (TexturePatch::ConstPtr texture_patch : texture_patches) {
                    PackRefusal const & r = texture_patch->get_pack_refusal();
                    if (texture_patch->get_packed_image() == NULL || r.clamped == 0) continue;
                    clamped += r.clamped;
                    with_clamped += 1;
                }
                if (clamped > 0)
                    std::cout << "\t[PATCH18] " << when << ": " << clamped << " values outside -0.5 .. 1.5 outside the faces clamped into it, in "
                        << with_clamped << " packed patches" << std::endl;
            } else {
                std::snprintf(sizes, sizeof(sizes), "%.2f GiB", held / gib);
                std::cout << "\t[PATCH18] off (--no_patch18), " << when << ": " << texture_patches.size()
                    << " texture patches as float, " << pixels / 1000000 << " million pixels take " << sizes << std::endl;
            }
        };
        patch18_report("cut from the photos");
        step_timer.step("texture patches");

        if (conf.settings.global_seam_leveling) {
            std::cout << "Running global seam leveling:" << std::endl;
            tex::global_seam_leveling(graph, mesh, mesh_info, vertex_projection_infos, &texture_patches);
            timer.measure("Running global seam leveling");
            patch18_report("after global seam leveling");
            step_timer.step("global seam leveling");
        } else {
            ProgressCounter texture_patch_counter("Calculating validity masks for texture patches", texture_patches.size());
            #pragma omp parallel for schedule(dynamic)
#if !defined(_MSC_VER)
            for (std::size_t i = 0; i < texture_patches.size(); ++i) {
#else
            for (std::int64_t i = 0; i < texture_patches.size(); ++i) {
#endif
                texture_patch_counter.progress<SIMPLE>();
                TexturePatch::Ptr texture_patch = texture_patches[i];
                std::vector<math::Vec3f> patch_adjust_values(texture_patch->get_faces().size() * 3, math::Vec3f(0.0f));
                texture_patch->adjust_colors(patch_adjust_values);
                texture_patch_counter.inc();
            }
            timer.measure("Calculating texture patch validity masks");
            step_timer.step("texture patch validity masks");
        }

        if (conf.settings.local_seam_leveling) {
            std::cout << "Running local seam leveling:" << std::endl;
            tex::local_seam_leveling(graph, mesh, vertex_projection_infos, &texture_patches);
            patch18_report("after local seam leveling");
            step_timer.step("local seam leveling");
        }
        timer.measure("Running local seam leveling");

        /* Generate texture atlases. */
        std::cout << "Generating texture atlases:" << std::endl;

        bool grayscale = texture_views.front().is_grayscale();
        tex::generate_texture_atlases(&texture_patches, conf.settings, &texture_atlases, type, grayscale,
            conf.out_prefix);
        step_timer.step("texture atlases");
    }
    step_timer.step("texture patches freed");

    /* Create and write out obj model. */
    {
        std::cout << "Building objmodel:" << std::endl;
        tex::Model model;
        tex::build_model(mesh, texture_atlases, &model);
        timer.measure("Building OBJ model");
        step_timer.step("model built");

        std::cout << "\tSaving model... " << std::flush;
        tex::Model::save(model, conf.out_prefix);
        std::cout << "done." << std::endl;
        timer.measure("Saving");
        step_timer.step("model saved");
    }

    std::cout << "Whole texturing procedure took: " << wtimer.get_elapsed_sec() << "s" << std::endl;
    timer.measure("Total");
    if (conf.write_timings) {
        timer.write_to_file(conf.out_prefix + "_timings.csv");
    }

    if (conf.write_view_selection_model) {
        texture_atlases.clear();
        std::cout << "Generating debug texture patches:" << std::endl;
        {
            tex::TexturePatches texture_patches;
            generate_debug_embeddings(&texture_views);
            tex::VertexProjectionInfos vertex_projection_infos; // Will only be written
            tex::generate_texture_patches(graph, mesh, mesh_info, &texture_views,
                conf.settings, &vertex_projection_infos, &texture_patches);
            tex::generate_texture_atlases(&texture_patches, conf.settings, &texture_atlases, type, false);
        }

        std::cout << "Building debug objmodel:" << std::endl;
        {
            tex::Model model;
            tex::build_model(mesh, texture_atlases, &model);
            std::cout << "\tSaving model... " << std::flush;
            tex::Model::save(model, conf.out_prefix + "_view_selection");
            std::cout << "done." << std::endl;
        }
    }

    /* Remove temporary files. */
    for (util::fs::File const & file : util::fs::Directory(tmp_dir)) {
        util::fs::unlink(util::fs::join_path(file.path, file.name).c_str());
    }
    util::fs::rmdir(tmp_dir.c_str());

    return EXIT_SUCCESS;
}
