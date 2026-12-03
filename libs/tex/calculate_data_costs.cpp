/*
 * Copyright (C) 2015, Nils Moehrle, Michael Waechter
 * TU Darmstadt - Graphics, Capture and Massively Parallel Computing
 * All rights reserved.
 *
 * This software may be modified and distributed under the terms
 * of the BSD 3-Clause license. See the LICENSE.txt file for details.
 */

#include <numeric>
#include <algorithm>
#include <map>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include <mve/image_color.h>
#include <acc/bvh_tree.h>
#include <Eigen/Core>
#include <Eigen/LU>

#include "util.h"
#include "histogram.h"
#include "texturing.h"
#include "sparse_table.h"
#include "progress_counter.h"
#include "step_timer.h"

typedef acc::BVHTree<unsigned int, math::Vec3f> BVHTree;

TEX_NAMESPACE_BEGIN

/**
 * Dampens the quality of all views in which the face's projection
 * has a much different color than in the majority of views.
 * Returns whether the outlier removal was successfull.
 *
 * @param infos contains information about one face seen from several views
 * @param settings runtime configuration.
 */
bool
photometric_outlier_detection(std::vector<FaceProjectionInfo> * infos, Settings const & settings) {
    if (infos->size() == 0) return true;

    /* Configuration variables. */

    double const gauss_rejection_threshold = 6e-3;

    /* If all covariances drop below this we stop outlier detection. */
    double const minimal_covariance = 5e-4;

    int const outlier_detection_iterations = 10;
    int const minimal_num_inliers = 4;

    float outlier_removal_factor = std::numeric_limits<float>::signaling_NaN();
    switch (settings.outlier_removal) {
        case OUTLIER_REMOVAL_NONE: return true;
        case OUTLIER_REMOVAL_GAUSS_CLAMPING:
            outlier_removal_factor = 1.0f;
        break;
        case OUTLIER_REMOVAL_GAUSS_DAMPING:
            outlier_removal_factor = 0.2f;
        break;
    }

    Eigen::MatrixX3d inliers(infos->size(), 3);
    std::vector<std::uint32_t> is_inlier(infos->size(), 1);
    for (std::size_t row = 0; row < infos->size(); ++row) {
        inliers.row(row) = mve_to_eigen(infos->at(row).mean_color).cast<double>();
    }

    Eigen::RowVector3d var_mean;
    Eigen::Matrix3d covariance;
    Eigen::Matrix3d covariance_inv;

    for (int i = 0; i < outlier_detection_iterations; ++i) {

        if (inliers.rows() < minimal_num_inliers) {
            return false;
        }

        /* Calculate the inliers' mean color and color covariance. */
        var_mean = inliers.colwise().mean();
        Eigen::MatrixX3d centered = inliers.rowwise() - var_mean;
        covariance = (centered.adjoint() * centered) / double(inliers.rows() - 1);

        /* If all covariances are very small we stop outlier detection
         * and only keep the inliers (set quality of outliers to zero). */
        if (covariance.array().abs().maxCoeff() < minimal_covariance) {
            for (std::size_t row = 0; row < infos->size(); ++row) {
                if (!is_inlier[row]) infos->at(row).quality = 0.0f;
            }
            return true;
        }

        /* Invert the covariance. FullPivLU is not the fastest way but
         * it gives feedback about numerical stability during inversion. */
        Eigen::FullPivLU<Eigen::Matrix3d> lu(covariance);
        if (!lu.isInvertible()) {
            return false;
        }
        covariance_inv = lu.inverse();

        /* Compute new number of inliers (all views with a gauss value above a threshold). */
        for (std::size_t row = 0; row < infos->size(); ++row) {
            Eigen::RowVector3d color = mve_to_eigen(infos->at(row).mean_color).cast<double>();
            double gauss_value = multi_gauss_unnormalized<double, 3>(color, var_mean, covariance_inv);
            is_inlier[row] = (gauss_value >= gauss_rejection_threshold ? 1 : 0);
        }
        /* Resize Eigen matrix accordingly and fill with new inliers. */
        inliers.resize(std::accumulate(is_inlier.begin(), is_inlier.end(), 0), Eigen::NoChange);
        for (std::size_t row = 0, inlier_row = 0; row < infos->size(); ++row) {
            if (is_inlier[row]) {
                inliers.row(inlier_row++) = mve_to_eigen(infos->at(row).mean_color).cast<double>();
            }
        }
    }

    covariance_inv *= outlier_removal_factor;
    for (FaceProjectionInfo & info : *infos) {
        Eigen::RowVector3d color = mve_to_eigen(info.mean_color).cast<double>();
        double gauss_value = multi_gauss_unnormalized<double, 3>(color, var_mean, covariance_inv);
        assert(0.0 <= gauss_value && gauss_value <= 1.0);
        switch(settings.outlier_removal) {
            case OUTLIER_REMOVAL_NONE: return true;
            case OUTLIER_REMOVAL_GAUSS_DAMPING:
                info.quality *= gauss_value;
            break;
            case OUTLIER_REMOVAL_GAUSS_CLAMPING:
                if (gauss_value < gauss_rejection_threshold) info.quality = 0.0f;
            break;
        }
    }
    return true;
}

/* PATCH19 v6: the ground under the mesh, a grid written by ODX from PDAL's ground points (the grid PATCH8 makes in
 * wire_ground.py, gaps filled): "HAMGRD01", int32 nx, int32 ny, float64 west, float64 north, float64 cell, then nx * ny
 * float32 heights, row 0 the northernmost; mesh coordinates. */
struct GroundGrid {
    int nx = 0, ny = 0;
    double west = 0.0, north = 0.0, cell = 0.0;
    std::vector<float> z;

    /* the ground height at (x, y), bilinear; NaN more than one cell outside the grid */
    float height(double x, double y) const {
        double const fx = (x - west) / cell - 0.5;
        double const fy = (north - y) / cell - 0.5;
        if (fx < -1.5 || fy < -1.5 || fx > nx + 0.5 || fy > ny + 0.5) return std::numeric_limits<float>::quiet_NaN();
        double const cx = std::min(std::max(fx, 0.0), nx - 1.0);
        double const cy = std::min(std::max(fy, 0.0), ny - 1.0);
        int const x0 = std::min(static_cast<int>(cx), nx - 1), y0 = std::min(static_cast<int>(cy), ny - 1);
        int const x1 = std::min(x0 + 1, nx - 1), y1 = std::min(y0 + 1, ny - 1);
        double const ax = cx - x0, ay = cy - y0;
        double const top = z[y0 * nx + x0] * (1.0 - ax) + z[y0 * nx + x1] * ax;
        double const bottom = z[y1 * nx + x0] * (1.0 - ax) + z[y1 * nx + x1] * ax;
        return static_cast<float>(top * (1.0 - ay) + bottom * ay);
    }
};

static bool
read_ground_grid(std::string const & path, GroundGrid * g) {
    std::ifstream in(path.c_str(), std::ios::binary);
    if (!in) return false;
    char magic[8];
    if (!in.read(magic, 8) || std::string(magic, 8) != "HAMGRD01") return false;
    std::int32_t nx, ny;
    double west, north, cell;
    if (!in.read(reinterpret_cast<char *>(&nx), 4) || !in.read(reinterpret_cast<char *>(&ny), 4)
        || !in.read(reinterpret_cast<char *>(&west), 8) || !in.read(reinterpret_cast<char *>(&north), 8)
        || !in.read(reinterpret_cast<char *>(&cell), 8)) return false;
    if (nx <= 0 || ny <= 0 || !(cell > 0.0) || static_cast<double>(nx) * ny > 2e9) return false;
    g->z.resize(static_cast<std::size_t>(nx) * ny);
    if (!in.read(reinterpret_cast<char *>(g->z.data()), static_cast<std::streamsize>(g->z.size() * sizeof(float)))) return false;
    g->nx = nx; g->ny = ny; g->west = west; g->north = north; g->cell = cell;
    return true;
}

void
calculate_face_projection_infos(mve::TriangleMesh::ConstPtr mesh,
    std::vector<TextureView> * texture_views, Settings const & settings,
    FaceProjectionInfos * face_projection_infos) {

    std::vector<unsigned int> const & faces = mesh->get_faces();
    std::vector<math::Vec3f> const & vertices = mesh->get_vertices();
    mve::TriangleMesh::NormalList const & face_normals = mesh->get_face_normals();

    std::size_t const num_views = texture_views->size();

    float const patch19_level_cos = std::cos(MATH_DEG2RAD(settings.hidden_level_angle));

    /* PATCH19 v6: which faces are tried - those within ground_face_height of the ground (roads, yards, kerbs and the
     * foot of a wall), not the crowns of trees or the roofs themselves. v5 tried every face: on Pityer the bumps of the
     * tree crowns, metres high, hid each other, 12.6 % of the faces had only "hidden" views and the texture patches went
     * from 7,974 to 17,381. Without a ground grid: the faces within 30 deg of level only (the scope of v3). */
    std::vector<std::uint8_t> patch19_face;
    if (settings.nadir_mode && settings.geometric_visibility_test) {
        std::size_t const num_faces = faces.size() / 3;
        patch19_face.assign(num_faces, 0);
        GroundGrid grid;
        bool const have_grid = !settings.ground_grid_file.empty() && read_ground_grid(settings.ground_grid_file, &grid);
        std::size_t tried = 0;
        float const level30 = std::cos(MATH_DEG2RAD(30.0f));
        for (std::size_t f = 0; f < num_faces; ++f) {
            math::Vec3f const centre = (vertices[faces[3 * f]] + vertices[faces[3 * f + 1]] + vertices[faces[3 * f + 2]]) / 3.0f;
            bool yes;
            if (have_grid) {
                float const g = grid.height(centre[0], centre[1]);
                yes = (g == g) && centre[2] - g <= settings.ground_face_height;
            } else {
                yes = std::abs(face_normals[f][2]) >= level30;
            }
            patch19_face[f] = yes ? 1 : 0;
            tried += yes ? 1 : 0;
        }
        if (have_grid)
            std::cout << "\t[PATCH19] ground grid " << grid.nx << " x " << grid.ny << " cells of " << grid.cell << " m: "
                << tried << " of " << num_faces << " faces lie within " << settings.ground_face_height
                << " m of the ground and are tried" << std::endl;
        else
            std::cout << "\t[PATCH19] " << (settings.ground_grid_file.empty() ? "no ground grid given" : "the ground grid cannot be read: " + settings.ground_grid_file)
                << ", so only the " << tried << " of " << num_faces << " faces within 30 deg of level are tried" << std::endl;
    }

    util::WallTimer timer;
    std::cout << "\tBuilding BVH from " << faces.size() / 3 << " faces... " << std::flush;
    BVHTree bvh_tree(faces, vertices);
    std::cout << "done. (Took: " << timer.get_elapsed() << " ms)" << std::endl;

    ProgressCounter view_counter("\tCalculating face qualities", num_views);
    #pragma omp parallel
    {
        std::vector<std::pair<std::size_t, FaceProjectionInfo> > projected_face_view_infos;

        #pragma omp for schedule(dynamic)
#if !defined(_MSC_VER)
        for (std::uint16_t j = 0; j < static_cast<std::uint16_t>(num_views); ++j) {
#else
        for (std::int32_t j = 0; j < num_views; ++j) {
#endif
            view_counter.progress<SIMPLE>();

            TextureView * texture_view = &texture_views->at(j);
            texture_view->load_image();
            if (texture_view->get_image()->get_type() == mve::IMAGE_TYPE_FLOAT){
               texture_view->generate_validity_mask<float>();
            }else if (texture_view->get_image()->get_type() == mve::IMAGE_TYPE_UINT16){
               texture_view->generate_validity_mask<uint16_t>();
            }else{
               texture_view->generate_validity_mask<uint8_t>();
            }

            if (settings.data_term == DATA_TERM_GMI) {
                if (texture_view->get_image()->get_type() == mve::IMAGE_TYPE_FLOAT){
                    texture_view->generate_gradient_magnitude<float>();
                    texture_view->erode_validity_mask();
                }else if (texture_view->get_image()->get_type() == mve::IMAGE_TYPE_UINT16){
                    texture_view->generate_gradient_magnitude<uint16_t>();
                    texture_view->erode_validity_mask();
                }else{
                    texture_view->generate_gradient_magnitude<uint8_t>();
                    texture_view->erode_validity_mask();
                }
            }else if (settings.nadir_mode){
                texture_view->erode_validity_mask();
            }

            math::Vec3f const & view_pos = texture_view->get_pos();
            math::Vec3f const & viewing_direction = texture_view->get_viewing_direction();

            for (std::size_t i = 0; i < faces.size(); i += 3) {
                std::size_t face_id = i / 3;

                math::Vec3f const & v1 = vertices[faces[i]];
                math::Vec3f const & v2 = vertices[faces[i + 1]];
                math::Vec3f const & v3 = vertices[faces[i + 2]];
                math::Vec3f const & face_normal = face_normals[face_id];
                math::Vec3f const face_center = (v1 + v2 + v3) / 3.0f;

                /* Check visibility and compute quality */

                math::Vec3f view_to_face_vec = (face_center - view_pos).normalized();
                math::Vec3f face_to_view_vec = (view_pos - face_center).normalized();
                math::Vec3f up(0, 0, 1);

                /* Skip culling if the face is close to vertical
                   and 2.5D mode is enabled */
                bool vertical = false;
                if (settings.nadir_mode && fabs(up.dot(face_normal)) < 0.5) vertical = true;
                
                if (!vertical){
                    /* Backface and basic frustum culling */
                    float viewing_angle = face_to_view_vec.dot(face_normal);
                    if (viewing_angle < 0.0f || viewing_direction.dot(view_to_face_vec) < 0.0f)
                        continue;

                    if (std::acos(viewing_angle) > MATH_DEG2RAD(settings.nadir_mode ? 90.0f : 75.0f))
                        continue;
                }

                /* Projects into the valid part of the TextureView? */
                if (!texture_view->inside(v1, v2, v3))
                    continue;

                bool visible = true;
                if (!vertical && settings.geometric_visibility_test) {
                    /* Viewing rays do not collide? */

                    math::Vec3f const * samples[] = {&v1, &v2, &v3};
                    // TODO: random monte carlo samples...

                    for (std::size_t k = 0; k < sizeof(samples) / sizeof(samples[0]); ++k) {
                        BVHTree::Ray ray;
                        ray.origin = *samples[k];
                        ray.dir = view_pos - ray.origin;
                        ray.tmax = ray.dir.norm();
                        ray.tmin = ray.tmax * 0.0001f;
                        ray.dir.normalize();

                        BVHTree::Hit hit;
                        if (bvh_tree.intersect(ray, &hit)) {
                            visible = false;
                            break;
                        }
                    }
                    if (!visible && !settings.nadir_mode) continue;
                }

                /* PATCH19 (v5): in nadir mode, does the ray to the camera cross the surface anywhere at least
                 * hidden_min_height above the face? Then a roof or a wall stands between the face and the camera, not a
                 * bump of the surface next to it. Every crossing counts, not only the nearest: at the foot of a wall the
                 * nearest is the slope the 2.5D mesh makes there (v2 measured only that one and missed the roof behind
                 * it), and the mesh rounds a roof edge off, so a ray started 1.5 m higher passed under it (v4: at the
                 * Alfonso curb photo 09-28-05 crosses the roof 8.2 to 8.9 m above the faces it painted red). Also for
                 * the steep faces the stock test skips (vertical): only this flag, their visibility for texrecon itself
                 * stays as it was. A face that the stock test found visible is not tried (its rays cross nothing). */
                bool hidden_high = false;
                if (!patch19_face.empty() && patch19_face[face_id] && (vertical || !visible)
                    && std::abs(up.dot(face_normal)) >= patch19_level_cos) {
                    math::Vec3f const centre = (v1 + v2 + v3) / 3.0f;
                    math::Vec3f const * corners[] = {&v1, &v2, &v3};
                    math::Vec3f const * centre_only[] = {&centre};
                    /* steep faces (many, and small next to a wall): their centre only; the others: every corner, as
                     * the stock test */
                    math::Vec3f const * const * samples = vertical ? centre_only : corners;
                    std::size_t const num_samples = vertical ? 1 : 3;
                    for (std::size_t k = 0; k < num_samples && !hidden_high; ++k) {
                        BVHTree::Ray ray;
                        ray.origin = *samples[k];
                        ray.dir = view_pos - ray.origin;
                        float const length = ray.dir.norm();
                        ray.dir.normalize();
                        ray.tmax = length;
                        ray.tmin = length * 0.0001f;
                        /* every surface the ray crosses on its way to the camera, nearest first, until one lies at least
                         * hidden_min_height above the face (the ray rises, so the later ones lie higher) */
                        for (int crossing = 0; crossing < 64; ++crossing) {
                            BVHTree::Hit hit;
                            if (!bvh_tree.intersect(ray, &hit)) break;
                            if (hit.t * ray.dir[2] >= settings.hidden_min_height) {
                                hidden_high = true;
                                break;
                            }
                            ray.tmin = hit.t + std::max(0.0001f, hit.t * 0.00001f);
                            ray.tmax = length;
                        }
                    }
                }

                FaceProjectionInfo info = {j, static_cast<std::uint8_t>(hidden_high ? 1 : 0), 0.0f, math::Vec3f(0.0f, 0.0f, 0.0f)};

                /* Calculate quality. */
                if (texture_view->get_image()->get_type() == mve::IMAGE_TYPE_FLOAT){
                    texture_view->get_face_info<float>(v1, v2, v3, &info, settings);
                }else if (texture_view->get_image()->get_type() == mve::IMAGE_TYPE_UINT16){
                    texture_view->get_face_info<uint16_t>(v1, v2, v3, &info, settings);
                }else{
                    texture_view->get_face_info<uint8_t>(v1, v2, v3, &info, settings);
                }

                if (info.quality == 0.0) continue;

                if (settings.nadir_mode){
                    float m1 = up.dot(face_to_view_vec);
                    float m2 = up.dot(viewing_direction);
                    float score = (m1*m1)*(m1*m1)*(m2*m2);
                    if (!visible) info.quality = 1.0f * score;
                    else{
                        info.quality = std::max(1.0f, 10000.0f * score);
                    }
                }

                /* Change color space. */
                mve::image::color_rgb_to_ycbcr(*(info.mean_color));

                std::pair<std::size_t, FaceProjectionInfo> pair(face_id, info);
                projected_face_view_infos.push_back(pair);
            }

            texture_view->release_image();
            texture_view->release_validity_mask();
            if (settings.data_term == DATA_TERM_GMI) {
                texture_view->release_gradient_magnitude();
            }
            view_counter.inc();
        }

        //std::sort(projected_face_view_infos.begin(), projected_face_view_infos.end());

        #pragma omp critical
        {
            for (std::size_t i = projected_face_view_infos.size(); 0 < i; --i) {
                std::size_t face_id = projected_face_view_infos[i - 1].first;
                FaceProjectionInfo const & info = projected_face_view_infos[i - 1].second;
                face_projection_infos->at(face_id).push_back(info);
            }
            projected_face_view_infos.clear();
        }
    }
}

void
postprocess_face_infos(Settings const & settings,
        FaceProjectionInfos * face_projection_infos,
        DataCosts * data_costs, float * quality_percentile) {

    StepTimer step_timer;
    ProgressCounter face_counter("\tPostprocessing face infos",
        face_projection_infos->size());
    #pragma omp parallel for schedule(dynamic)
#if !defined(_MSC_VER)
    for (std::size_t i = 0; i < face_projection_infos->size(); ++i) {
#else
    for (std::int64_t i = 0; i < face_projection_infos->size(); ++i) {
#endif
        face_counter.progress<SIMPLE>();

        std::vector<FaceProjectionInfo> & infos = face_projection_infos->at(i);
        if (settings.outlier_removal != OUTLIER_REMOVAL_NONE) {
            photometric_outlier_detection(&infos, settings);

            infos.erase(std::remove_if(infos.begin(), infos.end(),
                [](FaceProjectionInfo const & info) -> bool {return info.quality == 0.0f;}),
                infos.end());
        }
        std::sort(infos.begin(), infos.end());

        face_counter.inc();
    }
    step_timer.step("outliers removed and views sorted per face");

    /* PATCH9: the maximum, the histogram and the costs on all cores (the same values as on one core: the maximum and the
     * bin counts do not depend on the order, and every face fills only its own column, in the same order). */
    std::int64_t const num_faces = static_cast<std::int64_t>(face_projection_infos->size());

    /* Determine the function for the normlization. */
    float max_quality = 0.0f;
    #pragma omp parallel
    {
        float thread_max = 0.0f;
        #pragma omp for schedule(dynamic, 65536)
        for (std::int64_t i = 0; i < num_faces; ++i)
            for (FaceProjectionInfo const & info : face_projection_infos->at(i))
                thread_max = std::max(thread_max, info.quality);
        #pragma omp critical
        max_quality = std::max(max_quality, thread_max);
    }

    Histogram hist_qualities(0.0f, max_quality, 10000);
    #pragma omp parallel
    {
        Histogram thread_hist(0.0f, max_quality, 10000);
        #pragma omp for schedule(dynamic, 65536)
        for (std::int64_t i = 0; i < num_faces; ++i)
            for (FaceProjectionInfo const & info : face_projection_infos->at(i))
                thread_hist.add_value(info.quality);
        #pragma omp critical
        hist_qualities.add(thread_hist);
    }
    float percentile = hist_qualities.get_approx_percentile(0.995f);
    if (quality_percentile != nullptr) *quality_percentile = percentile;
    step_timer.step("highest quality and its 99.5 % mark");

    /* Calculate the costs. */
    #pragma omp parallel for schedule(dynamic, 65536)
    for (std::int64_t i = 0; i < num_faces; ++i) {
        std::vector<FaceProjectionInfo> & infos = face_projection_infos->at(i);
        DataCosts::Column column;
        column.reserve(infos.size());
        for (FaceProjectionInfo const & info : infos) {

            /* Clamp to percentile and normalize. */
            float normalized_quality = std::min(1.0f, info.quality / percentile);
            float data_cost = (1.0f - normalized_quality);
            column.push_back(std::make_pair(info.view_id, data_cost));
        }
        data_costs->set_column(static_cast<std::uint32_t>(i), std::move(column));

        /* Ensure that all memory is freeed. */
        infos = std::vector<FaceProjectionInfo>();
    }
    data_costs->count_values();
    step_timer.step("cost table (" + std::to_string(data_costs->get_nnz()) + " costs)");

    std::cout << "\tMaximum quality of a face within an image: " << max_quality << std::endl;
    std::cout << "\tClamping qualities to " << percentile << " within normalization." << std::endl;
}

/* PATCH4: a square of the forced views file. */
struct ForcedSquare {
    std::string label;
    std::string image_name;
    int view_id;
    float xmin, ymin, xmax, ymax;
};

/**
 * PATCH4: reads the forced views file, one square per line: label image_name xmin ymin xmax ymax
 * (mesh coordinates, '#' starts a comment line). image_name is matched against the view's image file name,
 * with or without the extension the undistorted image adds (282-01_x.JPG matches 282-01_x.JPG.tif).
 */
std::vector<ForcedSquare>
read_forced_squares(std::string const & filename, std::vector<TextureView> const & texture_views) {
    std::vector<ForcedSquare> squares;
    std::ifstream in(filename.c_str());
    if (!in.good()) {
        std::cout << "\t[PATCH4] Cannot read the forced views file " << filename << std::endl;
        return squares;
    }

    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream fields(line);
        ForcedSquare square;
        if (!(fields >> square.label >> square.image_name >> square.xmin >> square.ymin >> square.xmax >> square.ymax)) {
            std::cout << "\t[PATCH4] Ignoring malformed line: " << line << std::endl;
            continue;
        }

        square.view_id = -1;
        std::string const prefix = square.image_name + ".";
        for (std::size_t j = 0; j < texture_views.size(); ++j) {
            std::string const & path = texture_views[j].get_image_file();
            std::size_t const slash = path.find_last_of("/\\");
            std::string const name = (slash == std::string::npos) ? path : path.substr(slash + 1);
            if (name == square.image_name || name.compare(0, prefix.size(), prefix) == 0) {
                square.view_id = static_cast<int>(j);
                break;
            }
        }
        if (square.view_id < 0) {
            std::cout << "\t[PATCH4] " << square.label << ": " << square.image_name
                << " is not one of the views, left as is" << std::endl;
            continue;
        }
        squares.push_back(square);
    }
    return squares;
}

/**
 * PATCH4: a face whose centre lies inside a square keeps that square's view as its only candidate, if the view
 * sees it, so neither the photometric outlier removal nor the view selection can choose another view there.
 * Where squares overlap, the square whose centre is nearest to the face wins.
 */
void
force_views(mve::TriangleMesh::ConstPtr mesh, std::vector<TextureView> const & texture_views,
    std::string const & filename, FaceProjectionInfos * face_projection_infos) {
    std::vector<ForcedSquare> const squares = read_forced_squares(filename, texture_views);
    if (squares.empty()) return;

    std::vector<unsigned int> const & faces = mesh->get_faces();
    std::vector<math::Vec3f> const & vertices = mesh->get_vertices();
    std::vector<std::size_t> num_forced(squares.size(), 0);
    std::vector<std::size_t> num_unseen(squares.size(), 0);

    for (std::size_t i = 0; i < faces.size(); i += 3) {
        math::Vec3f const center = (vertices[faces[i]] + vertices[faces[i + 1]] + vertices[faces[i + 2]]) / 3.0f;

        int best = -1;
        float best_distance = 0.0f;
        for (std::size_t s = 0; s < squares.size(); ++s) {
            ForcedSquare const & square = squares[s];
            if (center[0] < square.xmin || center[0] > square.xmax || center[1] < square.ymin || center[1] > square.ymax)
                continue;
            float const dx = center[0] - (square.xmin + square.xmax) / 2.0f;
            float const dy = center[1] - (square.ymin + square.ymax) / 2.0f;
            float const distance = dx * dx + dy * dy;
            if (best < 0 || distance < best_distance) {
                best = static_cast<int>(s);
                best_distance = distance;
            }
        }
        if (best < 0) continue;

        std::vector<FaceProjectionInfo> & infos = face_projection_infos->at(i / 3);
        int const view_id = squares[best].view_id;
        auto const it = std::find_if(infos.begin(), infos.end(),
            [view_id](FaceProjectionInfo const & info) -> bool {return static_cast<int>(info.view_id) == view_id;});
        if (it == infos.end()) {
            num_unseen[best] += 1;
            continue;
        }
        FaceProjectionInfo const forced = *it;
        infos.assign(1, forced);
        num_forced[best] += 1;
    }

    for (std::size_t s = 0; s < squares.size(); ++s) {
        std::cout << "\t[PATCH4] " << squares[s].label << ": " << squares[s].image_name << " forced on "
            << num_forced[s] << " faces, " << num_unseen[s] << " faces of the square not seen by it" << std::endl;
    }
}

/* PATCH7: a box of the masked boxes file, in pixels of the view's image. */
struct MaskedBox {
    float x0, y0, x1, y1;
};

/**
 * PATCH7: reads the masked boxes file, one box per line: image_name x0 y0 x1 y1, more fields ignored ('#' starts a
 * comment line). image_name is matched against the view's image file name as in read_forced_squares. Returns the boxes
 * of every view (same index as texture_views).
 */
std::vector<std::vector<MaskedBox> >
read_masked_boxes(std::string const & filename, std::vector<TextureView> const & texture_views, bool quiet = false) {
    std::vector<std::vector<MaskedBox> > boxes(texture_views.size());
    std::ifstream in(filename.c_str());
    if (!in.good()) {
        if (!quiet) std::cout << "\t[PATCH7] Cannot read the masked boxes file " << filename << std::endl;
        return boxes;
    }

    std::map<std::string, std::size_t> by_name;
    for (std::size_t j = 0; j < texture_views.size(); ++j) {
        std::string const & path = texture_views[j].get_image_file();
        std::size_t const slash = path.find_last_of("/\\");
        by_name[(slash == std::string::npos) ? path : path.substr(slash + 1)] = j;
    }

    std::size_t num_boxes = 0;
    std::size_t num_unknown = 0;
    std::string last_name;
    long last_view = -1;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream fields(line);
        std::string name;
        MaskedBox box;
        if (!(fields >> name >> box.x0 >> box.y0 >> box.x1 >> box.y1)) {
            if (!quiet) std::cout << "\t[PATCH7] Ignoring malformed line: " << line << std::endl;
            continue;
        }
        if (name != last_name) {
            last_name = name;
            last_view = -1;
            std::map<std::string, std::size_t>::const_iterator const it = by_name.find(name);
            if (it != by_name.end()) {
                last_view = static_cast<long>(it->second);
            } else {
                std::string const prefix = name + ".";
                for (std::map<std::string, std::size_t>::const_iterator e = by_name.begin(); e != by_name.end(); ++e) {
                    if (e->first.compare(0, prefix.size(), prefix) == 0) {
                        last_view = static_cast<long>(e->second);
                        break;
                    }
                }
            }
        }
        if (last_view < 0) {
            num_unknown += 1;
            continue;
        }
        boxes[last_view].push_back(box);
        num_boxes += 1;
    }

    if (quiet) return boxes;
    std::size_t num_views = 0;
    for (std::size_t j = 0; j < boxes.size(); ++j)
        if (!boxes[j].empty()) num_views += 1;
    std::cout << "\t[PATCH7] " << num_boxes << " boxes in " << num_views << " of " << texture_views.size() << " views";
    if (num_unknown > 0) std::cout << " (" << num_unknown << " boxes of images that are not views, left out)";
    std::cout << std::endl;
    return boxes;
}

/* PATCH7: whether the face (v1, v2, v3), projected into the view, touches one of the view's boxes. */
bool
face_touches_box(TextureView const & view, std::vector<MaskedBox> const & view_boxes,
    math::Vec3f const & v1, math::Vec3f const & v2, math::Vec3f const & v3) {
    if (view_boxes.empty()) return false;
    math::Vec2f const p1 = view.get_pixel_coords(v1);
    math::Vec2f const p2 = view.get_pixel_coords(v2);
    math::Vec2f const p3 = view.get_pixel_coords(v3);
    float const xmin = std::min(p1[0], std::min(p2[0], p3[0]));
    float const xmax = std::max(p1[0], std::max(p2[0], p3[0]));
    float const ymin = std::min(p1[1], std::min(p2[1], p3[1]));
    float const ymax = std::max(p1[1], std::max(p2[1], p3[1]));
    for (std::size_t b = 0; b < view_boxes.size(); ++b) {
        MaskedBox const & box = view_boxes[b];
        if (xmax >= box.x0 && xmin <= box.x1 && ymax >= box.y0 && ymin <= box.y1) return true;
    }
    return false;
}

/**
 * PATCH7: a view in which the face's projection touches a box is dropped as a candidate for that face, as long as at
 * least one view without a box sees the face; a face that every view sees with a box keeps all its views (a vehicle
 * parked during all flights stays). Runs after force_views (a forced face has one candidate, which is always kept) and
 * after prioritize_surveys (which already moved a face whose survey has a vehicle in every view to an older survey).
 */
void
mask_views(mve::TriangleMesh::ConstPtr mesh, std::vector<TextureView> const & texture_views,
    std::vector<std::vector<MaskedBox> > const & boxes, FaceProjectionInfos * face_projection_infos) {
    std::vector<unsigned int> const & faces = mesh->get_faces();
    std::vector<math::Vec3f> const & vertices = mesh->get_vertices();
    std::int64_t const num_faces = static_cast<std::int64_t>(face_projection_infos->size());

    long long faces_cleared = 0;
    long long faces_all_boxed = 0;
    long long views_dropped = 0;

    #pragma omp parallel for schedule(dynamic, 1024) reduction(+:faces_cleared,faces_all_boxed,views_dropped)
    for (std::int64_t f = 0; f < num_faces; ++f) {
        std::vector<FaceProjectionInfo> & infos = face_projection_infos->at(f);
        if (infos.empty()) continue;

        math::Vec3f const & v1 = vertices[faces[f * 3]];
        math::Vec3f const & v2 = vertices[faces[f * 3 + 1]];
        math::Vec3f const & v3 = vertices[faces[f * 3 + 2]];

        std::vector<char> boxed(infos.size(), 0);
        std::size_t num_boxed = 0;
        for (std::size_t k = 0; k < infos.size(); ++k) {
            if (face_touches_box(texture_views[infos[k].view_id], boxes[infos[k].view_id], v1, v2, v3)) {
                boxed[k] = 1;
                num_boxed += 1;
            }
        }

        if (num_boxed == 0) continue;
        if (num_boxed == infos.size()) {
            faces_all_boxed += 1;
            continue;
        }

        std::vector<FaceProjectionInfo> kept;
        kept.reserve(infos.size() - num_boxed);
        for (std::size_t k = 0; k < infos.size(); ++k)
            if (!boxed[k]) kept.push_back(infos[k]);
        infos.swap(kept);
        faces_cleared += 1;
        views_dropped += static_cast<long long>(num_boxed);
    }

    std::cout << "\t[PATCH7] " << faces_cleared << " faces painted only from views without a vehicle or person on them ("
        << views_dropped << " views left out), " << faces_all_boxed
        << " faces with one in every view that sees them, left as they are" << std::endl;
}

/* PATCH8: overhead wire masks per view and tile, in mesh coordinates (written by ODX's wire_masks.py). */
struct GroundMasks {
    double x0, y0, tile, cell;
    int nx, ny, n;
    /* per tile (ty * nx + tx): (view index into texture_views, offset of its mask in bits), sorted by view */
    std::vector<std::vector<std::pair<int, std::size_t> > > tiles;
    std::vector<unsigned char> bits;
    /* HAMWIRE2: every mask is followed by its checked cells (mask_bytes further on); HAMWIRE1: the whole tile was checked */
    bool has_checked = false;
    std::size_t mask_bytes = 0;
};

/* PATCH8: one cell of a view's mask (offset of the mask, bit of the cell): 0 clean, 1 wire, 2 not checked there. */
inline int
ground_cell(GroundMasks const & g, std::size_t offset, std::size_t bit) {
    if (g.has_checked && !((g.bits[offset + g.mask_bytes + (bit >> 3)] >> (7 - (bit & 7))) & 1)) return 2;
    return ((g.bits[offset + (bit >> 3)] >> (7 - (bit & 7))) & 1) ? 1 : 0;
}

template <typename T>
bool read_value(std::ifstream & in, T * value) {
    in.read(reinterpret_cast<char *>(value), sizeof(T));
    return static_cast<bool>(in);
}

/**
 * PATCH8: reads the wire masks file: magic HAMWIRE1 or HAMWIRE2, x0 y0 tile cell (doubles), nx ny n (int32), the view
 * names, then per mask: tile x, tile y, view (int32) and n * n bits (row 0 = north, numpy packbits order), in HAMWIRE2
 * followed by n * n bits of the cells checked in that view. Views are matched by image name as in read_forced_squares.
 * Returns false if the file cannot be read.
 */
bool
read_ground_masks(std::string const & filename, std::vector<TextureView> const & texture_views, GroundMasks * g,
    bool quiet = false) {
    std::ifstream in(filename.c_str(), std::ios::binary);
    char magic[8];
    if (!in.good() || !in.read(magic, 8) || (std::string(magic, 8) != "HAMWIRE1" && std::string(magic, 8) != "HAMWIRE2")) {
        std::cout << "\t[PATCH8] Cannot read the wire masks file " << filename << std::endl;
        return false;
    }
    std::int32_t nx, ny, n, num_names;
    if (!read_value(in, &g->x0) || !read_value(in, &g->y0) || !read_value(in, &g->tile) || !read_value(in, &g->cell)
        || !read_value(in, &nx) || !read_value(in, &ny) || !read_value(in, &n) || !read_value(in, &num_names)) {
        std::cout << "\t[PATCH8] The wire masks file is damaged: " << filename << std::endl;
        return false;
    }
    g->nx = nx; g->ny = ny; g->n = n;
    g->has_checked = std::string(magic, 8) == "HAMWIRE2";

    std::map<std::string, std::size_t> by_name;
    for (std::size_t j = 0; j < texture_views.size(); ++j) {
        std::string const & path = texture_views[j].get_image_file();
        std::size_t const slash = path.find_last_of("/\\");
        by_name[(slash == std::string::npos) ? path : path.substr(slash + 1)] = j;
    }
    std::vector<int> view_of(num_names, -1);
    for (std::int32_t k = 0; k < num_names; ++k) {
        std::uint16_t len;
        if (!read_value(in, &len)) return false;
        std::string name(len, ' ');
        if (len > 0 && !in.read(&name[0], len)) return false;
        std::map<std::string, std::size_t>::const_iterator const it = by_name.find(name);
        if (it != by_name.end()) {
            view_of[k] = static_cast<int>(it->second);
        } else {
            std::string const prefix = name + ".";
            for (std::map<std::string, std::size_t>::const_iterator e = by_name.begin(); e != by_name.end(); ++e) {
                if (e->first.compare(0, prefix.size(), prefix) == 0) {
                    view_of[k] = static_cast<int>(e->second);
                    break;
                }
            }
        }
    }

    std::int64_t num_masks;
    if (!read_value(in, &num_masks)) return false;
    std::size_t const mask_bytes = (static_cast<std::size_t>(n) * n + 7) / 8;
    std::size_t const record = mask_bytes * (g->has_checked ? 2 : 1);
    g->mask_bytes = mask_bytes;
    g->tiles.assign(static_cast<std::size_t>(nx) * ny, std::vector<std::pair<int, std::size_t> >());
    g->bits.resize(static_cast<std::size_t>(num_masks) * record);
    std::size_t used = 0, unknown = 0;
    for (std::int64_t m = 0; m < num_masks; ++m) {
        std::int32_t tx, ty, k;
        if (!read_value(in, &tx) || !read_value(in, &ty) || !read_value(in, &k)) return false;
        if (!in.read(reinterpret_cast<char *>(&g->bits[used * record]), record)) return false;
        if (k < 0 || k >= num_names || view_of[k] < 0 || tx < 0 || ty < 0 || tx >= nx || ty >= ny) {
            unknown += 1;
            continue;
        }
        g->tiles[static_cast<std::size_t>(ty) * nx + tx].push_back(std::make_pair(view_of[k], used * record));
        used += 1;
    }
    g->bits.resize(used * record);
    for (std::size_t t = 0; t < g->tiles.size(); ++t)
        std::sort(g->tiles[t].begin(), g->tiles[t].end());

    if (quiet) return true;
    std::cout << "\t[PATCH8] " << used << " wire masks read (" << nx << " x " << ny << " tiles of " << g->tile << " m)";
    if (unknown > 0) std::cout << ", " << unknown << " of images that are not views left out";
    std::cout << std::endl;
    return true;
}

/**
 * PATCH8: for each face, the views whose mask has a wire under the face, and the views not checked there, are dropped
 * as candidates, as long as at least one view checked there has no wire under it. Otherwise (a wire in every view checked
 * there, which split_wire_faces keeps to faces at its smallest size) only the checked views with the fewest wire cells
 * under the face stay; a face no view was checked on keeps its views. Runs after force_views and mask_views.
 */
void
mask_ground(mve::TriangleMesh::ConstPtr mesh, std::vector<TextureView> const & texture_views,
    std::string const & filename, FaceProjectionInfos * face_projection_infos) {
    GroundMasks g;
    if (!read_ground_masks(filename, texture_views, &g)) return;

    std::vector<unsigned int> const & faces = mesh->get_faces();
    std::vector<math::Vec3f> const & vertices = mesh->get_vertices();
    std::int64_t const num_faces = static_cast<std::int64_t>(face_projection_infos->size());
    int const max_cells = 64;

    long long faces_cleared = 0;
    long long faces_without_clean = 0;
    long long views_dropped = 0;

    #pragma omp parallel for schedule(dynamic, 1024) reduction(+:faces_cleared,faces_without_clean,views_dropped)
    for (std::int64_t f = 0; f < num_faces; ++f) {
        std::vector<FaceProjectionInfo> & infos = face_projection_infos->at(f);
        if (infos.empty()) continue;

        math::Vec3f const & v1 = vertices[faces[f * 3]];
        math::Vec3f const & v2 = vertices[faces[f * 3 + 1]];
        math::Vec3f const & v3 = vertices[faces[f * 3 + 2]];
        double const xmin = std::min(v1[0], std::min(v2[0], v3[0]));
        double const xmax = std::max(v1[0], std::max(v2[0], v3[0]));
        double const ymin = std::min(v1[1], std::min(v2[1], v3[1]));
        double const ymax = std::max(v1[1], std::max(v2[1], v3[1]));
        long gx0 = static_cast<long>(std::floor((xmin - g.x0) / g.cell));
        long gx1 = static_cast<long>(std::floor((xmax - g.x0) / g.cell));
        long gy0 = static_cast<long>(std::floor((ymin - g.y0) / g.cell));
        long gy1 = static_cast<long>(std::floor((ymax - g.y0) / g.cell));
        if (gx1 - gx0 >= max_cells) gx1 = gx0 + max_cells - 1;
        if (gy1 - gy0 >= max_cells) gy1 = gy0 + max_cells - 1;
        if (gx1 < 0 || gy1 < 0 || gx0 >= static_cast<long>(g.nx) * g.n || gy0 >= static_cast<long>(g.ny) * g.n) continue;

        /* 0 clean, 1 wire, 2 not checked there; and the wire cells under the face */
        std::vector<char> state(infos.size(), 0);
        std::vector<int> wire_cells(infos.size(), 0);
        std::size_t num_clean = 0;
        for (std::size_t k = 0; k < infos.size(); ++k) {
            int const view = static_cast<int>(infos[k].view_id);
            char st = 0;
            int cells = 0;
            long last_tile = -1;
            std::size_t offset = 0;
            bool have = false;
            for (long gy = gy0; gy <= gy1 && st != 2; ++gy) {
                for (long gx = gx0; gx <= gx1; ++gx) {
                    if (gx < 0 || gy < 0 || gx >= static_cast<long>(g.nx) * g.n || gy >= static_cast<long>(g.ny) * g.n) { st = 2; break; }
                    long const tx = gx / g.n, ty = gy / g.n;
                    long const tile = ty * g.nx + tx;
                    if (tile != last_tile) {
                        last_tile = tile;
                        std::vector<std::pair<int, std::size_t> > const & t = g.tiles[tile];
                        std::vector<std::pair<int, std::size_t> >::const_iterator const it =
                            std::lower_bound(t.begin(), t.end(), std::make_pair(view, static_cast<std::size_t>(0)));
                        have = (it != t.end() && it->first == view);
                        if (have) offset = it->second;
                    }
                    if (!have) { st = 2; break; }
                    long const c = gx - tx * g.n;
                    long const r = g.n - 1 - (gy - ty * g.n);
                    std::size_t const bit = static_cast<std::size_t>(r) * g.n + static_cast<std::size_t>(c);
                    int const cell = ground_cell(g, offset, bit);
                    if (cell == 2) { st = 2; break; }
                    if (cell == 1) {
                        st = 1;
                        cells += 1;
                    }
                }
            }
            state[k] = st;
            wire_cells[k] = cells;
            if (st == 0) num_clean += 1;
        }

        if (num_clean == infos.size()) continue;
        if (num_clean == 0) {
            /* a wire in every view checked there (what is left after split_wire_faces): the views with the fewest wire
             * cells under the face, so that it is painted from the least wire there is */
            int fewest = -1;
            for (std::size_t k = 0; k < infos.size(); ++k)
                if (state[k] == 1 && (fewest < 0 || wire_cells[k] < fewest)) fewest = wire_cells[k];
            if (fewest < 0) continue;
            faces_without_clean += 1;
            std::vector<FaceProjectionInfo> kept;
            for (std::size_t k = 0; k < infos.size(); ++k)
                if (state[k] == 1 && wire_cells[k] == fewest) kept.push_back(infos[k]);
            views_dropped += static_cast<long long>(infos.size() - kept.size());
            infos.swap(kept);
            continue;
        }

        std::vector<FaceProjectionInfo> kept;
        kept.reserve(num_clean);
        for (std::size_t k = 0; k < infos.size(); ++k)
            if (state[k] == 0) kept.push_back(infos[k]);
        views_dropped += static_cast<long long>(infos.size() - num_clean);
        infos.swap(kept);
        faces_cleared += 1;
    }

    std::cout << "\t[PATCH8] " << faces_cleared << " faces painted only from views without a wire over them ("
        << views_dropped << " views left out), " << faces_without_clean
        << " faces with a wire in every view checked there, painted from the views with the fewest wire cells under them"
        << std::endl;
}

/* PATCH10: the survey of every view (same index as texture_views). */
struct ViewSurveys {
    std::vector<int> rank;          /* 0 = the newest survey */
    std::vector<char> reserve;      /* an older photo inside a newer survey */
    std::vector<std::string> label; /* per rank, for the console */
};

/**
 * PATCH10: reads the view surveys file (written by ODX's surveys.py), one view per line: image_name rank reserve [label]
 * ('#' starts a comment line). image_name is matched against the view's image file name as in read_forced_squares. A view
 * that is not in the file counts as the newest survey and not a reserve. Returns false when the file cannot be read or
 * holds fewer than two surveys.
 */
bool
read_view_surveys(std::string const & filename, std::vector<TextureView> const & texture_views, ViewSurveys * vs,
    bool quiet = false) {
    std::ifstream in(filename.c_str());
    if (!in.good()) {
        if (!quiet) std::cout << "\t[PATCH10] Cannot read the view surveys file " << filename << ", textured as one survey" << std::endl;
        return false;
    }

    std::map<std::string, std::size_t> by_name;
    for (std::size_t j = 0; j < texture_views.size(); ++j) {
        std::string const & path = texture_views[j].get_image_file();
        std::size_t const slash = path.find_last_of("/\\");
        by_name[(slash == std::string::npos) ? path : path.substr(slash + 1)] = j;
    }

    vs->rank.assign(texture_views.size(), -1);
    vs->reserve.assign(texture_views.size(), 0);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream fields(line);
        std::string name, label;
        int rank, reserve;
        if (!(fields >> name >> rank >> reserve) || rank < 0) {
            if (!quiet) std::cout << "\t[PATCH10] Ignoring malformed line: " << line << std::endl;
            continue;
        }
        fields >> label;
        long view = -1;
        std::map<std::string, std::size_t>::const_iterator const it = by_name.find(name);
        if (it != by_name.end()) {
            view = static_cast<long>(it->second);
        } else {
            std::string const prefix = name + ".";
            for (std::map<std::string, std::size_t>::const_iterator e = by_name.begin(); e != by_name.end(); ++e) {
                if (e->first.compare(0, prefix.size(), prefix) == 0) {
                    view = static_cast<long>(e->second);
                    break;
                }
            }
        }
        if (view < 0) continue;
        vs->rank[view] = rank;
        vs->reserve[view] = reserve ? 1 : 0;
        if (static_cast<std::size_t>(rank) >= vs->label.size()) vs->label.resize(rank + 1);
        if (!label.empty()) vs->label[rank] = label;
    }

    std::size_t unknown = 0;
    for (std::size_t j = 0; j < vs->rank.size(); ++j) {
        if (vs->rank[j] < 0) {
            vs->rank[j] = 0;
            unknown += 1;
        }
    }
    if (vs->label.empty()) vs->label.resize(1);
    for (std::size_t r = 0; r < vs->label.size(); ++r)
        if (vs->label[r].empty()) vs->label[r] = "survey " + std::to_string(r + 1);
    if (unknown > 0 && !quiet)
        std::cout << "\t[PATCH10] " << unknown << " views are not in the view surveys file, counted as the newest survey" << std::endl;
    if (vs->label.size() < 2) {
        if (!quiet) std::cout << "\t[PATCH10] One survey in the view surveys file, textured as usual" << std::endl;
        return false;
    }
    return true;
}

/* PATCH10: the survey a face is painted from (choose_survey). */
struct SurveyChoice {
    int chosen;          /* the survey (rank) that paints the face; num_ranks when only reserve views see it */
    int newest_within;   /* the newest survey with a view within survey_max_angle (the rule until 2026-11-12) */
    int newest_any;      /* the newest survey seeing it at all */
    int most_vertical;   /* index of the most straight-down view (reserve views not counted), -1 when none */
};

/**
 * PATCH10: the survey a face is painted from, given the n views that see it (survey rank, reserve flag, and up = cosine
 * of the angle between straight up and the direction to the view). The newest survey whose most straight-down view
 * (reserve views not counted) is within the limit: the larger of settings.survey_good_angle and the most straight-down
 * view of all surveys plus settings.survey_angle_margin, never beyond settings.survey_max_angle. When no survey is within
 * it, the survey of the most straight-down view. Used by prioritize_surveys and, for the same choice, by wire_face_state.
 */
static SurveyChoice
choose_survey(std::size_t n, int const * rank, char const * reserve, float const * up, int num_ranks,
    Settings const & settings) {
    SurveyChoice sc = {num_ranks, num_ranks, num_ranks, -1};
    float const cos_max = std::cos(MATH_DEG2RAD(settings.survey_max_angle));
    static thread_local std::vector<float> best;
    best.assign(num_ranks, -2.0f);
    for (std::size_t k = 0; k < n; ++k) {
        if (reserve[k]) continue;
        int const r = std::min(num_ranks - 1, rank[k]);
        sc.newest_any = std::min(sc.newest_any, r);
        if (up[k] >= cos_max) sc.newest_within = std::min(sc.newest_within, r);
        best[r] = std::max(best[r], up[k]);
        if (sc.most_vertical < 0 || up[k] > up[sc.most_vertical]) sc.most_vertical = static_cast<int>(k);
    }
    if (sc.most_vertical < 0) return sc;
    float const best_angle = std::acos(std::max(-1.0f, std::min(1.0f, up[sc.most_vertical]))) / MATH_DEG2RAD(1.0f);
    float const limit = std::min(settings.survey_max_angle,
        std::max(settings.survey_good_angle, best_angle + settings.survey_angle_margin));
    float const cos_limit = std::cos(MATH_DEG2RAD(limit));
    for (int r = 0; r < num_ranks; ++r) {
        if (best[r] >= cos_limit) {
            sc.chosen = r;
            break;
        }
    }
    if (sc.chosen == num_ranks) sc.chosen = std::min(num_ranks - 1, rank[sc.most_vertical]);
    return sc;
}

/**
 * PATCH8: whether a face (corners a, b, c) has a wire under it in every view checked there. The views checked there are
 * those with a mask on every tile under the face's bounding box (they see those tiles whole within 25 deg of straight
 * down); of those, only the views the face will be painted from count: with several surveys (vs not null) those of the
 * survey choose_survey picks among them (reserve views not counted), since prioritize_surveys paints the face from that
 * survey; with vehicle boxes (boxes not null, PATCH7) only the views without a vehicle or person on the face, when there
 * is one, since mask_views leaves the others out (and when every view of that survey has one, the views of the older
 * survey prioritize_surveys falls back to). Counting a view with a truck on the face as clean left the face whole, and
 * mask_views then dropped that view: the views left all had a wire, and a piece of wire came back in the orthophoto
 * wherever a vehicle stood (the NL roof test, a road with a truck in the photos of one flight). 0 when no view was
 * checked there, or one is clean.
 *
 * With block > 0 (cells per side of a block, about the smallest face split_wire_faces makes) it also tells whether cutting
 * the face smaller can help: 1 when it can, 2 when it cannot. Uncut, the face is painted from the view with the fewest
 * blocks with a wire; cut down to the smallest size, at best only the blocks with a wire in every one of those views keep
 * one. When the two differ by fewer than min_gain blocks, no smaller piece finds a clean view that the whole face does
 * not already have (the same spot marked in every view: a bundle of cables over it, or an edge the mesh has at the wrong
 * height), so the face is left whole. With block 0: 1 for a wire in every view.
 */
static int
wire_face_state(GroundMasks const & g, ViewSurveys const * vs, std::vector<std::vector<MaskedBox> > const * boxes,
    std::vector<TextureView> const & views, Settings const & settings, math::Vec3f const & a, math::Vec3f const & b,
    math::Vec3f const & c, int block = 0, int min_gain = 1) {
    double const xmin = std::min(a[0], std::min(b[0], c[0]));
    double const xmax = std::max(a[0], std::max(b[0], c[0]));
    double const ymin = std::min(a[1], std::min(b[1], c[1]));
    double const ymax = std::max(a[1], std::max(b[1], c[1]));
    long const gx0 = static_cast<long>(std::floor((xmin - g.x0) / g.cell));
    long gx1 = static_cast<long>(std::floor((xmax - g.x0) / g.cell));
    long const gy0 = static_cast<long>(std::floor((ymin - g.y0) / g.cell));
    long gy1 = static_cast<long>(std::floor((ymax - g.y0) / g.cell));
    long const width = static_cast<long>(g.nx) * g.n, height = static_cast<long>(g.ny) * g.n;
    if (gx0 < 0 || gy0 < 0 || gx1 >= width || gy1 >= height) return false;
    int const max_cells = 64;
    if (gx1 - gx0 >= max_cells) gx1 = gx0 + max_cells - 1;
    if (gy1 - gy0 >= max_cells) gy1 = gy0 + max_cells - 1;

    long const tx0 = gx0 / g.n, tx1 = gx1 / g.n, ty0 = gy0 / g.n, ty1 = gy1 / g.n;
    std::vector<std::pair<int, std::size_t> > const & first = g.tiles[ty0 * g.nx + tx0];
    if (first.empty()) return false;

    /* the views with a mask on every tile under the face, and the bit offset of each of those masks */
    struct Checked { int view; std::size_t offset[4]; };
    std::vector<Checked> checked;
    checked.reserve(first.size());
    for (std::size_t i = 0; i < first.size(); ++i) {
        Checked ch;
        ch.view = first[i].first;
        bool all = true;
        int slot = 0;
        for (long ty = ty0; ty <= ty1 && all; ++ty) {
            for (long tx = tx0; tx <= tx1; ++tx, ++slot) {
                if (slot >= 4) { all = false; break; }
                std::vector<std::pair<int, std::size_t> > const & t = g.tiles[ty * g.nx + tx];
                std::vector<std::pair<int, std::size_t> >::const_iterator const it =
                    std::lower_bound(t.begin(), t.end(), std::make_pair(ch.view, static_cast<std::size_t>(0)));
                if (it == t.end() || it->first != ch.view) { all = false; break; }
                ch.offset[slot] = it->second;
            }
        }
        if (all) checked.push_back(ch);
    }
    if (checked.empty()) return false;

    /* PATCH7: the views with a vehicle or person on the face */
    std::size_t const nc = checked.size();
    static thread_local std::vector<char> boxed, use;
    boxed.assign(nc, 0);
    use.assign(nc, 1);
    bool const have_boxes = boxes != nullptr && !boxes->empty();
    if (have_boxes) {
        for (std::size_t i = 0; i < nc; ++i) {
            int const v = checked[i].view;
            boxed[i] = face_touches_box(views[v], (*boxes)[v], a, b, c) ? 1 : 0;
        }
    }

    /* PATCH10: the survey prioritize_surveys paints the face from, chosen the same way among these views, and its vehicle
     * fallback to an older survey */
    if (vs != nullptr) {
        int const num_ranks = static_cast<int>(vs->label.size());
        float const cos_max = std::cos(MATH_DEG2RAD(settings.survey_max_angle));
        static thread_local std::vector<int> rk;
        static thread_local std::vector<char> rs;
        static thread_local std::vector<float> up;
        rk.resize(nc);
        rs.resize(nc);
        up.resize(nc);
        math::Vec3f const centre = (a + b + c) / 3.0f;
        for (std::size_t i = 0; i < nc; ++i) {
            int const v = checked[i].view;
            rk[i] = std::min(num_ranks - 1, vs->rank[v]);
            rs[i] = vs->reserve[v];
            up[i] = (views[v].get_pos() - centre).normalized()[2];
        }
        SurveyChoice const sc = choose_survey(nc, rk.data(), rs.data(), up.data(), num_ranks, settings);
        if (sc.most_vertical >= 0) {
            int const chosen = sc.chosen;
            bool fallback = false;
            if (have_boxes) {
                bool chosen_clean = false;
                for (std::size_t i = 0; i < nc; ++i)
                    if (rk[i] == chosen && !rs[i] && !boxed[i]) chosen_clean = true;
                if (!chosen_clean) {
                    int other = num_ranks;
                    for (std::size_t i = 0; i < nc; ++i)
                        if (rk[i] != chosen && up[i] >= cos_max && !boxed[i]) other = std::min(other, rk[i]);
                    if (other < num_ranks) {
                        for (std::size_t i = 0; i < nc; ++i)
                            use[i] = (rk[i] == other && up[i] >= cos_max && !boxed[i]) ? 1 : 0;
                        fallback = true;
                    }
                }
            }
            if (!fallback)
                for (std::size_t i = 0; i < nc; ++i) use[i] = (rk[i] == chosen && !rs[i]) ? 1 : 0;
        }
    }
    /* PATCH7: of those, mask_views leaves out the views with a box on the face, as long as one without is left */
    if (have_boxes) {
        bool any_free = false;
        for (std::size_t i = 0; i < nc; ++i)
            if (use[i] && !boxed[i]) any_free = true;
        if (any_free)
            for (std::size_t i = 0; i < nc; ++i)
                if (boxed[i]) use[i] = 0;
    }
    /* (a view with a mask on the tiles may still not have checked every cell under the face; it then counts neither way) */

    /* blocks of the bounding box (at most 64 x 64 cells): per view the blocks with a wire (view_blocks), and those with a
     * wire in every view so far (hard) */
    int const bw = block > 0 ? static_cast<int>((gx1 - gx0) / block + 1) : 0;
    int const bh = block > 0 ? static_cast<int>((gy1 - gy0) / block + 1) : 0;
    static thread_local std::vector<char> view_blocks, hard;
    if (block > 0) {
        view_blocks.assign(static_cast<std::size_t>(bw) * bh, 0);
        hard.assign(static_cast<std::size_t>(bw) * bh, 1);
    }
    int fewest = -1;

    bool any_wire = false;
    for (std::size_t i = 0; i < checked.size(); ++i) {
        if (!use[i]) continue;
        bool wire = false, unchecked = false;
        if (block > 0) std::fill(view_blocks.begin(), view_blocks.end(), 0);
        for (long gy = gy0; gy <= gy1 && !unchecked; ++gy) {
            for (long gx = gx0; gx <= gx1; ++gx) {
                long const tx = gx / g.n, ty = gy / g.n;
                int const slot = static_cast<int>((ty - ty0) * (tx1 - tx0 + 1) + (tx - tx0));
                long const col = gx - tx * g.n;
                long const row = g.n - 1 - (gy - ty * g.n);
                std::size_t const bit = static_cast<std::size_t>(row) * g.n + static_cast<std::size_t>(col);
                int const cell = ground_cell(g, checked[i].offset[slot], bit);
                if (cell == 2) { unchecked = true; break; }
                if (cell == 1) {
                    wire = true;
                    if (block > 0) view_blocks[((gy - gy0) / block) * bw + (gx - gx0) / block] = 1;
                }
            }
        }
        if (unchecked) continue;   /* not checked on all of the face: counts neither way */
        if (!wire) return 0;       /* a clean view */
        any_wire = true;
        if (block > 0) {
            int count = 0;
            for (std::size_t k = 0; k < view_blocks.size(); ++k) {
                count += view_blocks[k];
                hard[k] &= view_blocks[k];
            }
            if (fewest < 0 || count < fewest) fewest = count;
        }
    }
    if (!any_wire) return 0;
    if (block <= 0) return 1;
    int hard_blocks = 0;
    for (std::size_t k = 0; k < hard.size(); ++k) hard_blocks += hard[k];
    return (fewest - hard_blocks >= min_gain) ? 1 : 2;
}

/**
 * PATCH8: faces under wires made smaller, before anything else is computed on the mesh. mask_ground decides per face: a
 * face with a wire in every view checked there cannot be painted without one. The 2.5D mesh has about the same number of
 * faces whatever the area, so over a large area its faces are large (about 0.7 m over half a square kilometre, against
 * 0.3 m over a few blocks), and under a bundle of cables nearly every view has a wire somewhere in nearly every face, even
 * though each spot is clean in some view. Such a face is cut into four at the midpoints of its edges; a neighbour with two
 * or three cut edges is cut into four too, one with a single cut edge into two, so that no edge has a vertex in its middle
 * on one side only (that would leave a crack). Then the new faces are checked again, round after round, until each has a
 * clean view or its longest edge is at most settings.wire_split_min_edge. The new vertices lie on the old edges, so the
 * surface does not change; their colours and other values are the mean of the edge's ends, the normals are recomputed.
 * A face is cut only where a smaller piece can find a clean view (wire_face_state): where the same spot is marked in every
 * view, cutting never finds one, and over New Lucban cutting those as well made 1.9 million faces into 46 million. Only
 * the views the face will be painted from count (its survey, PATCH10, and the views without a vehicle on it, PATCH7).
 */
void
split_wire_faces(mve::TriangleMesh::Ptr mesh, std::vector<TextureView> const & texture_views, Settings const & settings) {
    if (settings.masked_ground_file.empty() || settings.wire_split_min_edge <= 0.0f) return;
    GroundMasks g;
    if (!read_ground_masks(settings.masked_ground_file, texture_views, &g, true)) return;
    ViewSurveys vs;
    bool const surveys = !settings.view_surveys_file.empty()
        && read_view_surveys(settings.view_surveys_file, texture_views, &vs, true);
    std::vector<std::vector<MaskedBox> > boxes;
    if (!settings.masked_boxes_file.empty())
        boxes = read_masked_boxes(settings.masked_boxes_file, texture_views, true);
    std::vector<std::vector<MaskedBox> > const * const boxes_ptr = boxes.empty() ? nullptr : &boxes;

    std::vector<unsigned int> & faces = mesh->get_faces();
    std::vector<math::Vec3f> & verts = mesh->get_vertices();
    mve::TriangleMesh::ColorList & vcolors = mesh->get_vertex_colors();
    mve::TriangleMesh::ConfidenceList & vconf = mesh->get_vertex_confidences();
    mve::TriangleMesh::ValueList & vvalues = mesh->get_vertex_values();
    mve::TriangleMesh::TexCoordList & vtex = mesh->get_vertex_texcoords();
    mve::TriangleMesh::ColorList & fcolors = mesh->get_face_colors();
    float const min_edge = settings.wire_split_min_edge;
    std::size_t const faces_before = faces.size() / 3;
    std::size_t const verts_before = verts.size();

    auto edge_key = [](unsigned int a, unsigned int b) -> std::uint64_t {
        if (a > b) std::swap(a, b);
        return (static_cast<std::uint64_t>(a) << 32) | b;
    };

    /* blocks of about the smallest face, in mask cells */
    int const block = std::max(1, static_cast<int>(std::lround(min_edge / g.cell)));
    int const min_gain = std::max(1, settings.wire_split_min_gain);

    /* faces to check in this round: all at first, then only those made in the round before. The state of every face
     * (0 a clean view or none checked, 1 cut, 2 a wire in every view but no smaller piece would find a clean one,
     * 3 a wire in every view at the smallest size) is kept for the faces that stay as they are. */
    std::vector<char> fresh(faces_before, 1);
    std::vector<char> state(faces_before, 0);
    int rounds = 0;
    long long first_wire = 0, first_cut = 0;
    for (int round = 1; round <= 13; ++round) {
        std::int64_t const nf = static_cast<std::int64_t>(faces.size() / 3);
        std::vector<char> red(nf, 0);
        long long need = 0, whole = 0;
        #pragma omp parallel for schedule(dynamic, 4096) reduction(+:need, whole)
        for (std::int64_t f = 0; f < nf; ++f) {
            if (!fresh[f]) continue;
            math::Vec3f const & a = verts[faces[f * 3]];
            math::Vec3f const & b = verts[faces[f * 3 + 1]];
            math::Vec3f const & c = verts[faces[f * 3 + 2]];
            float const longest = std::max((a - b).norm(), std::max((b - c).norm(), (c - a).norm()));
            if (longest <= min_edge) {
                state[f] = wire_face_state(g, surveys ? &vs : nullptr, boxes_ptr, texture_views, settings, a, b, c) != 0 ? 3 : 0;
                continue;
            }
            int const st = wire_face_state(g, surveys ? &vs : nullptr, boxes_ptr, texture_views, settings, a, b, c, block,
                min_gain);
            state[f] = static_cast<char>(st);
            if (st == 1) {
                red[f] = 1;
                need += 1;
            } else if (st == 2) {
                whole += 1;
            }
        }
        if (round == 1) {
            first_wire = need + whole;
            first_cut = need;
        }
        /* twelve rounds of cutting at most; the 13th only checks the faces made in the 12th */
        if (need == 0 || round == 13) break;
        rounds = round;

        /* the edges to cut: those of the red faces, and of every face with two or more of them (made red as well) */
        std::vector<std::uint64_t> cut;
        for (std::int64_t f = 0; f < nf; ++f) {
            if (!red[f]) continue;
            unsigned int const * v = &faces[f * 3];
            cut.push_back(edge_key(v[0], v[1])); cut.push_back(edge_key(v[1], v[2])); cut.push_back(edge_key(v[2], v[0]));
        }
        std::sort(cut.begin(), cut.end());
        cut.erase(std::unique(cut.begin(), cut.end()), cut.end());
        auto is_cut = [&cut](std::uint64_t k) { return std::binary_search(cut.begin(), cut.end(), k); };
        long long promoted = 0;
        for (bool changed = true; changed; ) {
            changed = false;
            std::vector<std::uint64_t> added;
            for (std::int64_t f = 0; f < nf; ++f) {
                if (red[f]) continue;
                unsigned int const * v = &faces[f * 3];
                std::uint64_t const k[3] = {edge_key(v[0], v[1]), edge_key(v[1], v[2]), edge_key(v[2], v[0])};
                int const m = (is_cut(k[0]) ? 1 : 0) + (is_cut(k[1]) ? 1 : 0) + (is_cut(k[2]) ? 1 : 0);
                if (m >= 2) {
                    red[f] = 1;
                    promoted += 1;
                    added.insert(added.end(), k, k + 3);
                    changed = true;
                }
            }
            if (changed) {
                cut.insert(cut.end(), added.begin(), added.end());
                std::sort(cut.begin(), cut.end());
                cut.erase(std::unique(cut.begin(), cut.end()), cut.end());
            }
        }

        /* a new vertex in the middle of every cut edge */
        std::size_t const nv = verts.size();
        std::vector<unsigned int> mid(cut.size());
        bool const has_colors = vcolors.size() == nv, has_conf = vconf.size() == nv;
        bool const has_values = vvalues.size() == nv, has_tex = vtex.size() == nv;
        for (std::size_t e = 0; e < cut.size(); ++e) {
            unsigned int const a = static_cast<unsigned int>(cut[e] >> 32);
            unsigned int const b = static_cast<unsigned int>(cut[e] & 0xffffffffu);
            mid[e] = static_cast<unsigned int>(verts.size());
            math::Vec3f const p = (verts[a] + verts[b]) * 0.5f;
            verts.push_back(p);
            if (has_colors) { math::Vec4f const q = (vcolors[a] + vcolors[b]) * 0.5f; vcolors.push_back(q); }
            if (has_conf) { float const q = (vconf[a] + vconf[b]) * 0.5f; vconf.push_back(q); }
            if (has_values) { float const q = (vvalues[a] + vvalues[b]) * 0.5f; vvalues.push_back(q); }
            if (has_tex) { math::Vec2f const q = (vtex[a] + vtex[b]) * 0.5f; vtex.push_back(q); }
        }
        auto middle = [&](unsigned int a, unsigned int b) -> long {
            std::uint64_t const k = edge_key(a, b);
            std::vector<std::uint64_t>::const_iterator const it = std::lower_bound(cut.begin(), cut.end(), k);
            return (it != cut.end() && *it == k) ? static_cast<long>(mid[it - cut.begin()]) : -1L;
        };

        /* the new faces, in the same turning direction as the old */
        std::vector<unsigned int> out;
        out.reserve(faces.size() + 9 * static_cast<std::size_t>(need + promoted));
        bool const has_fcolors = fcolors.size() == static_cast<std::size_t>(nf);
        mve::TriangleMesh::ColorList fout;
        std::vector<char> next_fresh, next_state;
        next_fresh.reserve(out.capacity() / 3);
        next_state.reserve(out.capacity() / 3);
        long long halved = 0;
        for (std::int64_t f = 0; f < nf; ++f) {
            unsigned int const a = faces[f * 3], b = faces[f * 3 + 1], c = faces[f * 3 + 2];
            long const ab = middle(a, b), bc = middle(b, c), ca = middle(c, a);
            std::size_t const before = out.size();
            if (red[f]) {
                unsigned int const m1 = ab, m2 = bc, m3 = ca;
                unsigned int const t[12] = {a, m1, m3, m1, b, m2, m3, m2, c, m1, m2, m3};
                out.insert(out.end(), t, t + 12);
            } else if (ab >= 0) {
                unsigned int const t[6] = {a, static_cast<unsigned int>(ab), c, static_cast<unsigned int>(ab), b, c};
                out.insert(out.end(), t, t + 6);
                halved += 1;
            } else if (bc >= 0) {
                unsigned int const t[6] = {a, b, static_cast<unsigned int>(bc), a, static_cast<unsigned int>(bc), c};
                out.insert(out.end(), t, t + 6);
                halved += 1;
            } else if (ca >= 0) {
                unsigned int const t[6] = {a, b, static_cast<unsigned int>(ca), static_cast<unsigned int>(ca), b, c};
                out.insert(out.end(), t, t + 6);
                halved += 1;
            } else {
                unsigned int const t[3] = {a, b, c};
                out.insert(out.end(), t, t + 3);
            }
            std::size_t const made = (out.size() - before) / 3;
            /* every face made in this round (four or two from one) is checked in the next; the others stay as they were */
            next_fresh.insert(next_fresh.end(), made, made > 1 ? 1 : 0);
            next_state.insert(next_state.end(), made, made > 1 ? 0 : state[f]);
            if (has_fcolors) fout.insert(fout.end(), made, fcolors[f]);
        }
        faces.swap(out);
        if (has_fcolors) fcolors.swap(fout);
        fresh.swap(next_fresh);
        state.swap(next_state);
        std::cout << "\t[PATCH8] Faces under wires, round " << round << ": " << need
            << " with a wire in every view checked there cut into four, where a smaller piece finds a clean view (and "
            << promoted << " neighbours), " << halved << " neighbours cut into two, " << faces.size() / 3
            << " faces now; " << whole << " left whole, where no smaller piece would" << std::endl;
    }

    /* the faces left with a wire in every view checked there, and why */
    long long left_whole = 0, left_small = 0, left_rounds = 0;
    for (std::size_t f = 0; f < state.size(); ++f) {
        if (state[f] == 2) left_whole += 1;
        else if (state[f] == 3) left_small += 1;
        else if (state[f] == 1) left_rounds += 1;
    }
    std::ostringstream left;
    left << "with a wire in every view checked there: " << left_whole << " where no smaller piece would find a clean view, "
        << left_small << " at the smallest size";
    if (left_rounds > 0) left << ", " << left_rounds << " after the last round";

    if (rounds == 0) {
        std::cout << "\t[PATCH8] Faces under wires: none cut (" << first_wire << " " << left.str() << ")" << std::endl;
        return;
    }
    /* the normals are recomputed by prepare_mesh */
    mesh->get_vertex_normals().clear();
    mesh->get_face_normals().clear();
    std::size_t const faces_after = faces.size() / 3;
    std::cout << "\t[PATCH8] Faces under wires split in " << rounds << " rounds, down to " << min_edge << " m: "
        << first_wire << " faces with a wire in every view checked there at first, " << first_cut << " of them cut; "
        << faces_before << " faces became " << faces_after << " (+"
        << (faces_after - faces_before) * 100 / std::max<std::size_t>(1, faces_before) << " %), "
        << verts.size() - verts_before << " vertices added. Left " << left.str() << std::endl;
}

/**
 * PATCH10: with photos of several surveys (months), each face is painted from one survey only, so that a building is never
 * painted half from one year and half from another. The survey is the newest whose most straight-down view (not counting
 * reserve views) is within max(survey_good_angle, the most straight-down view of any survey + survey_angle_margin) and
 * survey_max_angle (choose_survey): inside a newer survey's area it paints; at its edge, where it sees the face only at a
 * slant, an older survey that sees it clearly straighter down takes over, and where no survey is within the limit the
 * survey of the most straight-down view does. Only that survey's views stay candidates. When every view of that
 * survey has a vehicle or a person on the face (PATCH7 boxes), the newest other survey with a clean view within the angle
 * paints it instead (reserve views included: the ground under a parked car is better than the car). Reserve views (older
 * photos inside a newer survey) otherwise paint nothing; they keep their GCP squares through force_views, which runs
 * before. A face seen only by reserve views keeps them. Runs after force_views and before mask_views and mask_ground,
 * which then work inside the chosen survey (so wires never fall back to another survey).
 */
void
prioritize_surveys(mve::TriangleMesh::ConstPtr mesh, std::vector<TextureView> const & texture_views,
    Settings const & settings, std::vector<std::vector<MaskedBox> > const & boxes,
    FaceProjectionInfos * face_projection_infos) {
    ViewSurveys vs;
    if (!read_view_surveys(settings.view_surveys_file, texture_views, &vs)) return;

    std::vector<unsigned int> const & faces = mesh->get_faces();
    std::vector<math::Vec3f> const & vertices = mesh->get_vertices();
    std::int64_t const num_faces = static_cast<std::int64_t>(face_projection_infos->size());
    int const num_ranks = static_cast<int>(vs.label.size());
    float const cos_max = std::cos(MATH_DEG2RAD(settings.survey_max_angle));
    bool const have_boxes = !boxes.empty();

    std::vector<long long> by_rank(num_ranks, 0);
    long long edge_older = 0, slanted_older = 0, vehicle_older = 0, reserve_only = 0, restricted = 0;

    #pragma omp parallel
    {
        std::vector<long long> local_by_rank(num_ranks, 0);
        long long local_edge = 0, local_slanted = 0, local_vehicle = 0, local_reserve_only = 0, local_restricted = 0;

        #pragma omp for schedule(dynamic, 1024)
        for (std::int64_t f = 0; f < num_faces; ++f) {
            std::vector<FaceProjectionInfo> & infos = face_projection_infos->at(f);
            if (infos.empty()) continue;
            if (infos.size() == 1) {
                /* a GCP square, or a face only one view sees */
                local_by_rank[std::min(num_ranks - 1, vs.rank[infos[0].view_id])] += 1;
                continue;
            }

            math::Vec3f const & v1 = vertices[faces[f * 3]];
            math::Vec3f const & v2 = vertices[faces[f * 3 + 1]];
            math::Vec3f const & v3 = vertices[faces[f * 3 + 2]];
            math::Vec3f const center = (v1 + v2 + v3) / 3.0f;

            std::size_t const n = infos.size();
            std::vector<int> rank(n);
            std::vector<char> reserve(n), within(n);
            std::vector<float> up(n);
            for (std::size_t k = 0; k < n; ++k) {
                int const view = static_cast<int>(infos[k].view_id);
                rank[k] = std::min(num_ranks - 1, vs.rank[view]);
                reserve[k] = vs.reserve[view];
                up[k] = (texture_views[view].get_pos() - center).normalized()[2];
                within[k] = up[k] >= cos_max ? 1 : 0;
            }
            SurveyChoice const sc = choose_survey(n, rank.data(), reserve.data(), up.data(), num_ranks, settings);
            if (sc.most_vertical < 0) {
                local_reserve_only += 1;
                continue;
            }

            int chosen = sc.chosen;
            if (sc.newest_within == num_ranks) {
                if (chosen > sc.newest_any) local_edge += 1;
            } else if (chosen > sc.newest_within) {
                local_slanted += 1;
            }

            std::vector<char> keep(n, 0);
            std::size_t num_keep = 0;
            bool fallback = false;
            if (have_boxes) {
                std::vector<char> boxed(n, 0);
                bool chosen_clean = false;
                for (std::size_t k = 0; k < n; ++k) {
                    if (rank[k] != chosen && !within[k]) continue;
                    int const view = static_cast<int>(infos[k].view_id);
                    boxed[k] = face_touches_box(texture_views[view], boxes[view], v1, v2, v3) ? 1 : 0;
                    if (rank[k] == chosen && !reserve[k] && !boxed[k]) chosen_clean = true;
                }
                if (!chosen_clean) {
                    int other = num_ranks;
                    for (std::size_t k = 0; k < n; ++k)
                        if (rank[k] != chosen && within[k] && !boxed[k]) other = std::min(other, rank[k]);
                    if (other < num_ranks) {
                        for (std::size_t k = 0; k < n; ++k) {
                            if (rank[k] == other && within[k] && !boxed[k]) {
                                keep[k] = 1;
                                num_keep += 1;
                            }
                        }
                        chosen = other;
                        fallback = true;
                        local_vehicle += 1;
                    }
                }
            }
            if (!fallback) {
                for (std::size_t k = 0; k < n; ++k) {
                    if (rank[k] == chosen && !reserve[k]) {
                        keep[k] = 1;
                        num_keep += 1;
                    }
                }
            }

            local_by_rank[chosen] += 1;
            if (num_keep == n || num_keep == 0) continue;
            std::vector<FaceProjectionInfo> kept;
            kept.reserve(num_keep);
            for (std::size_t k = 0; k < n; ++k)
                if (keep[k]) kept.push_back(infos[k]);
            infos.swap(kept);
            local_restricted += 1;
        }

        #pragma omp critical
        {
            for (int r = 0; r < num_ranks; ++r) by_rank[r] += local_by_rank[r];
            edge_older += local_edge;
            slanted_older += local_slanted;
            vehicle_older += local_vehicle;
            reserve_only += local_reserve_only;
            restricted += local_restricted;
        }
    }

    std::cout << "\t[PATCH10] Faces by survey:";
    for (int r = 0; r < num_ranks; ++r)
        std::cout << (r ? ", " : " ") << vs.label[r] << (r == 0 ? " (newest) " : " ") << by_rank[r];
    std::cout << std::endl;
    std::cout << "\t[PATCH10] " << restricted << " faces painted from one survey only; " << edge_older
        << " near the edge of a newer survey painted from an older one (no newer view within " << settings.survey_max_angle
        << " deg); " << slanted_older << " that a newer survey sees only at a slant painted from an older one that sees "
        << "them straighter down (limit: the larger of " << settings.survey_good_angle << " deg and the straightest view + "
        << settings.survey_angle_margin << " deg); " << vehicle_older << " under a vehicle or person painted from an older survey; "
        << reserve_only
        << " seen only by reserve views, left as they are" << std::endl;
}

/**
 * PATCH11: in the 2.5D mesh (nadir mode) every wall is a steep slope from the roof edge down to the ground, often wider
 * than the wall since the mesh is smoothed. A slanted view paints that slope with the wall's face, or with the roof
 * edge shifted outward (a dark band, a roof edge moved onto the road); a view from nearly straight above sees what lies
 * above every point of the slope: the roof where the roof is, the ground where the ground is, which is what an orthophoto
 * shows. So a face more than settings.steep_face_angle from level keeps only its views within settings.steep_view_margin
 * of its most straight-down view (the angle between straight up and the direction from the face to the view). Runs last,
 * on the views PATCH10, PATCH7 and PATCH8 left. Not in the 3D model (no nadir mode), where a wall is painted face on.
 */
void
steep_faces(mve::TriangleMesh::ConstPtr mesh, std::vector<TextureView> const & texture_views, Settings const & settings,
    FaceProjectionInfos * face_projection_infos) {
    std::vector<unsigned int> const & faces = mesh->get_faces();
    std::vector<math::Vec3f> const & vertices = mesh->get_vertices();
    std::int64_t const num_faces = static_cast<std::int64_t>(face_projection_infos->size());
    float const cos_steep = std::cos(MATH_DEG2RAD(settings.steep_face_angle));
    float const margin = MATH_DEG2RAD(settings.steep_view_margin);

    long long steep = 0, restricted = 0, views_dropped = 0;

    #pragma omp parallel for schedule(dynamic, 1024) reduction(+:steep,restricted,views_dropped)
    for (std::int64_t f = 0; f < num_faces; ++f) {
        math::Vec3f const & v1 = vertices[faces[f * 3]];
        math::Vec3f const & v2 = vertices[faces[f * 3 + 1]];
        math::Vec3f const & v3 = vertices[faces[f * 3 + 2]];
        math::Vec3f const normal = (v2 - v1).cross(v3 - v1);
        float const len = normal.norm();
        if (len <= 0.0f || std::abs(normal[2]) / len >= cos_steep) continue;
        steep += 1;

        std::vector<FaceProjectionInfo> & infos = face_projection_infos->at(f);
        if (infos.size() < 2) continue;
        math::Vec3f const centre = (v1 + v2 + v3) / 3.0f;
        std::vector<float> angle(infos.size());
        float best = 4.0f;
        for (std::size_t k = 0; k < infos.size(); ++k) {
            float const up = (texture_views[infos[k].view_id].get_pos() - centre).normalized()[2];
            angle[k] = std::acos(std::max(-1.0f, std::min(1.0f, up)));
            best = std::min(best, angle[k]);
        }
        std::vector<FaceProjectionInfo> kept;
        kept.reserve(infos.size());
        for (std::size_t k = 0; k < infos.size(); ++k)
            if (angle[k] <= best + margin) kept.push_back(infos[k]);
        if (kept.size() == infos.size()) continue;
        views_dropped += static_cast<long long>(infos.size() - kept.size());
        infos.swap(kept);
        restricted += 1;
    }

    std::cout << "\t[PATCH11] " << steep << " steep faces (more than " << settings.steep_face_angle << " deg from level); "
        << restricted << " of them painted only from the views within " << settings.steep_view_margin
        << " deg of their most straight-down view (" << views_dropped << " views left out)" << std::endl;
}

/**
 * PATCH19: in nadir mode calculate_face_projection_infos keeps a view in which the mesh hides the face (a ray from one
 * of its corners to the camera hits the mesh: a roof between a road and a slanted camera) with quality = score (at most 1),
 * a view that sees it with quality = max(1, 10000 * score) (at least 1). Such a view could still paint the face once
 * PATCH7 (vehicles) and PATCH8 (wires) had left out the views that see it, and the photometric outlier removal can then
 * even leave out the remaining views that see it, as their colour (the road) is the minority against the hidden ones
 * (the roof): Alfonso Tabora, 23 May 2026, a corrugated roof painted on a road across a drainage grate. A face that
 * keeps at least one view that sees it loses its hidden views; a face with hidden views only keeps them (no hole, as
 * before).
 * v3: runs right after PATCH4 (forced GCP squares), before PATCH10, PATCH7, PATCH8, PATCH11 and the outlier removal. Run
 * after PATCH8 (v2), it came too late at the Alfonso grate: the vehicle and wire filters had already left out every view
 * that sees the road there, so only the roof views were left and were kept.
 * "hidden" is the hidden_high flag of calculate_face_projection_infos (v5: the ray to the camera crosses the surface at
 * least hidden_min_height above the face); the first version took every hit (quality below 1), also the bumps of a bushy mesh,
 * and on Pityer it doubled the texture patches. With PATCH19 off it only counts. kept (if given) receives, per face, the
 * hidden views it still has, for the report of how many faces they paint.
 */
void
drop_hidden_views(FaceProjectionInfos * face_projection_infos, Settings const & settings, HiddenHighViews * kept) {
    std::size_t const num_faces = face_projection_infos->size();
    long long faces_cleared = 0, views_dropped = 0, faces_only_hidden = 0, faces_with_views = 0;
    /* one core: it only reads a flag per view, and kept (if given) is filled in face order */
    for (std::size_t i = 0; i < num_faces; ++i) {
        std::vector<FaceProjectionInfo> & infos = face_projection_infos->at(i);
        if (infos.empty()) continue;
        faces_with_views += 1;
        std::size_t hidden = 0;
        for (FaceProjectionInfo const & info : infos)
            if (info.hidden_high) hidden += 1;
        if (hidden == 0) continue;
        if (hidden < infos.size()) {
            /* a view that sees the face is left: the hidden ones go (with PATCH19 on) */
            faces_cleared += 1;
            views_dropped += static_cast<long long>(hidden);
            if (settings.patch19) {
                infos.erase(std::remove_if(infos.begin(), infos.end(),
                    [](FaceProjectionInfo const & info) -> bool { return info.hidden_high != 0; }), infos.end());
                continue;
            }
        } else {
            faces_only_hidden += 1;
        }
        if (kept != nullptr) {
            std::vector<std::uint16_t> & ids = (*kept)[static_cast<std::uint32_t>(i)];
            for (FaceProjectionInfo const & info : infos)
                if (info.hidden_high) ids.push_back(info.view_id);
        }
    }
    char limits[128];
    if (settings.hidden_level_angle < 90.0f)
        std::snprintf(limits, sizeof(limits), "blocked %.1f m or more above a face within %.0f deg of level",
            settings.hidden_min_height, settings.hidden_level_angle);
    else
        std::snprintf(limits, sizeof(limits), "blocked %.1f m or more above the face", settings.hidden_min_height);
    std::cout << "\t[PATCH19] views " << limits << ": " << faces_cleared << " of "
        << faces_with_views << " faces " << (settings.patch19 ? "lost them" : "would lose them (PATCH19 off)") << " ("
        << views_dropped << " views), as a view that sees them is left; " << faces_only_hidden
        << " faces have only such views and keep them" << std::endl;
}

void
calculate_data_costs(mve::TriangleMesh::ConstPtr mesh, std::vector<TextureView> * texture_views,
    Settings const & settings, DataCosts * data_costs, float * quality_percentile, HiddenHighViews * hidden_high_views) {

    std::size_t const num_faces = mesh->get_faces().size() / 3;
    std::size_t const num_views = texture_views->size();

    if (num_faces > std::numeric_limits<std::uint32_t>::max())
        throw std::runtime_error("Exeeded maximal number of faces");
    if (num_views > std::numeric_limits<std::uint16_t>::max())
        throw std::runtime_error("Exeeded maximal number of views");

    StepTimer step_timer;
    FaceProjectionInfos face_projection_infos(num_faces);
    calculate_face_projection_infos(mesh, texture_views, settings, &face_projection_infos);
    step_timer.step("face qualities (BVH and every view)");
    if (!settings.forced_views_file.empty()) {
        force_views(mesh, *texture_views, settings.forced_views_file, &face_projection_infos);
        step_timer.step("[PATCH4] forced squares");
    }
    /* PATCH19 v3: before the survey choice (PATCH10), the vehicles (PATCH7) and the wires (PATCH8), so that they choose
     * among the views that see the face - and their own fallbacks (a vehicle in every view: keep them all; a wire in every
     * view: the fewest wire cells) never end on a roof that is not there */
    if (settings.nadir_mode && settings.geometric_visibility_test) {
        drop_hidden_views(&face_projection_infos, settings, hidden_high_views);
        step_timer.step("[PATCH19] hidden views");
    }
    std::vector<std::vector<MaskedBox> > boxes;
    if (!settings.masked_boxes_file.empty()) {
        boxes = read_masked_boxes(settings.masked_boxes_file, *texture_views);
    }
    if (!settings.view_surveys_file.empty()) {
        prioritize_surveys(mesh, *texture_views, settings, boxes, &face_projection_infos);
        step_timer.step("[PATCH10] newest survey first");
    }
    if (!boxes.empty()) {
        mask_views(mesh, *texture_views, boxes, &face_projection_infos);
        step_timer.step("[PATCH7] vehicles and people");
    }
    if (!settings.masked_ground_file.empty()) {
        mask_ground(mesh, *texture_views, settings.masked_ground_file, &face_projection_infos);
        step_timer.step("[PATCH8] overhead wires");
    }
    if (settings.nadir_mode && settings.steep_face_angle > 0.0f) {
        steep_faces(mesh, *texture_views, settings, &face_projection_infos);
        step_timer.step("[PATCH11] steep faces");
    }
    postprocess_face_infos(settings, &face_projection_infos, data_costs, quality_percentile);
}

TEX_NAMESPACE_END
