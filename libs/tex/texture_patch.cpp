/*
 * Copyright (C) 2015, Nils Moehrle
 * TU Darmstadt - Graphics, Capture and Massively Parallel Computing
 * All rights reserved.
 *
 * This software may be modified and distributed under the terms
 * of the BSD 3-Clause license. See the LICENSE.txt file for details.
 */

#include <set>

#include <math/functions.h>
#include <mve/image_color.h>
#include <mve/image_tools.h>
#include <mve/mesh_io_ply.h>

#include "texture_patch.h"

TexturePatch::TexturePatch(int label, std::vector<std::size_t> const & faces,
    std::vector<math::Vec2f>  const & texcoords, mve::FloatImage::Ptr image)
    : label(label), faces(faces), texcoords(texcoords), image(image) {

    validity_mask = mve::ByteImage::create(get_width(), get_height(), 1);
    validity_mask->fill(255);
    blending_mask = mve::ByteImage::create(get_width(), get_height(), 1);
}

/* PATCH18: a pixel value v packed as round((v - PACK_LOW) * PACK_SCALE): 65,536 steps from -0.5 to 1.5 */
static float const PACK_LOW = -0.5f;
static float const PACK_SCALE = 65535.0f / 2.0f;

static inline uint16_t
pack_value(float v) {
    return static_cast<uint16_t>((v - PACK_LOW) * PACK_SCALE + 0.5f);
}

static inline float
unpack_value(uint16_t q) {
    return static_cast<float>(q) / PACK_SCALE + PACK_LOW;
}

TexturePatch::TexturePatch(int label, std::vector<std::size_t> const & faces,
    std::vector<math::Vec2f>  const & texcoords, mve::ByteImage::Ptr bytes)
    : label(label), faces(faces), texcoords(texcoords), keep_packed(true) {

    /* the values the float patch held (byte_to_float_image: v / 255), packed */
    packed = mve::RawImage::create(bytes->width(), bytes->height(), bytes->channels());
    for (int i = 0; i < bytes->get_value_amount(); ++i)
        packed->at(i) = pack_value(static_cast<float>(bytes->at(i)) / 255.0f);

    validity_mask = mve::ByteImage::create(get_width(), get_height(), 1);
    validity_mask->fill(255);
    blending_mask = mve::ByteImage::create(get_width(), get_height(), 1);
}

TexturePatch::TexturePatch(TexturePatch const & texture_patch) {
    label = texture_patch.label;
    faces = std::vector<std::size_t>(texture_patch.faces);
    texcoords = std::vector<math::Vec2f>(texture_patch.texcoords);
    if (texture_patch.image != NULL) image = texture_patch.image->duplicate();
    if (texture_patch.packed != NULL) packed = texture_patch.packed->duplicate();
    keep_packed = texture_patch.keep_packed;
    validity_mask = texture_patch.validity_mask->duplicate();
    if (texture_patch.blending_mask != NULL) {
        blending_mask = texture_patch.blending_mask->duplicate();
    }
}

const float sqrt_2 = sqrt(2);

void
TexturePatch::to_float(void) {
    if (image != NULL || packed == NULL) return;
    image = mve::FloatImage::create(packed->width(), packed->height(), packed->channels());
    for (int i = 0; i < packed->get_value_amount(); ++i)
        image->at(i) = unpack_value(packed->at(i));
    packed.reset();
}

mve::ByteImage::Ptr
TexturePatch::atlas_bytes(void) const {
    if (image != NULL) return mve::image::float_to_byte_image(image, 0.0f, 1.0f);
    /* as float_to_byte_image(image, 0, 1) would make of the unpacked values: clipped to 0 .. 1, times 255, rounded */
    mve::ByteImage::Ptr out = mve::ByteImage::create(packed->width(), packed->height(), packed->channels());
    for (int i = 0; i < packed->get_value_amount(); ++i) {
        float const value = 255.0f * std::min(1.0f, std::max(0.0f, unpack_value(packed->at(i))));
        out->at(i) = static_cast<uint8_t>(value + 0.5f);
    }
    return out;
}

void
TexturePatch::to_packed(void) {
    if (!keep_packed || image == NULL) return;
    /* a value beyond the packed range (-0.5 .. 1.5) inside a face, or not a number, leaves the patch float, as before PATCH18; a value
     * beyond it outside the faces (the ring of one pixel around them, or elsewhere) is clamped into it (v3: on Pityer all of them lay
     * in the ring, and they kept about half of the pixels float). What was found is kept for the report. */
    float const low = PACK_LOW, high = PACK_LOW + 65535.0f / PACK_SCALE;
    PackRefusal found;
    bool any = false;
    int const channels = image->channels();
    for (int i = 0; i < image->get_value_amount(); ++i) {
        float const v = image->at(i);
        bool const nan = v != v;
        if (nan) found.not_a_number++;
        else {
            if (!any) { found.lowest = found.highest = v; any = true; }
            found.lowest = std::min(found.lowest, v);
            found.highest = std::max(found.highest, v);
            if (v < low) found.below++;
            else if (v > high) found.above++;
            else continue;
        }
        /* where it lies (PATCH18 check, 2026-12-02: values from -1579 to 1463 on Pityer - in pixels of the map or not?) */
        int const pixel = i / channels;
        uint8_t const blend = blending_mask != NULL ? blending_mask->at(pixel, 0) : 0;
        if (blend == 255 || blend == 128) {
            found.in_face++;
            if (!nan) {
                if (!found.number_in_face) { found.lowest_in_face = found.highest_in_face = v; found.number_in_face = true; }
                found.lowest_in_face = std::min(found.lowest_in_face, v);
                found.highest_in_face = std::max(found.highest_in_face, v);
            }
        } else if (blend == 64) found.in_ring++;
        else found.elsewhere++;
        if (!nan && blend != 255 && blend != 128) found.clamped++;
    }
    refusal = found;
    if (found.refused()) return;
    /* v3: packed, the values outside the range outside the faces clamped into it (found.clamped of them, kept for the
     * report; refused() is false) */
    packed = mve::RawImage::create(image->width(), image->height(), image->channels());
    for (int i = 0; i < image->get_value_amount(); ++i)
        packed->at(i) = pack_value(std::min(high, std::max(low, image->at(i))));
    image.reset();
}

void
TexturePatch::adjust_colors(std::vector<math::Vec3f> const & adjust_values) {
    assert(blending_mask != NULL);

    /* PATCH18: float while the colours change, packed again afterwards */
    to_float();

    validity_mask->fill(0);

    mve::FloatImage::Ptr iadjust_values = mve::FloatImage::create(get_width(), get_height(), 3);
    for (std::size_t i = 0; i < texcoords.size(); i += 3) {
        math::Vec2f v1 = texcoords[i];
        math::Vec2f v2 = texcoords[i + 1];
        math::Vec2f v3 = texcoords[i + 2];

        Tri tri(v1, v2, v3);

        float area = tri.get_area();
        if (area < std::numeric_limits<float>::epsilon()) continue;

        Rect<float> aabb = tri.get_aabb();
        int const min_x = static_cast<int>(std::floor(aabb.min_x)) - texture_patch_border;
        int const min_y = static_cast<int>(std::floor(aabb.min_y)) - texture_patch_border;
        int const max_x = static_cast<int>(std::ceil(aabb.max_x)) + texture_patch_border;
        int const max_y = static_cast<int>(std::ceil(aabb.max_y)) + texture_patch_border;
        assert(0 <= min_x && max_x <= get_width());
        assert(0 <= min_y && max_y <= get_height());

        for (int y = min_y; y < max_y; ++y) {
            for (int x = min_x; x < max_x; ++x) {

                math::Vec3f bcoords = tri.get_barycentric_coords(x, y);
                bool inside = bcoords.minimum() >= 0.0f;
                if (inside) {
                    assert(x != 0 && y != 0);
                    for (int c = 0; c < 3; ++c) {
                        iadjust_values->at(x, y, c) = math::interpolate(
                            adjust_values[i][c], adjust_values[i + 1][c], adjust_values[i + 2][c],
                            bcoords[0], bcoords[1], bcoords[2]);
                    }
                    validity_mask->at(x, y, 0) = 255;
                    blending_mask->at(x, y, 0) = 255;
                } else {

                    if (validity_mask->at(x, y, 0) == 255)
                        continue;

                    /* Check whether the pixels distance from the triangle is more than one pixel. */
                    float ha = 2.0f * -bcoords[0] * area / (v2 - v3).norm();
                    float hb = 2.0f * -bcoords[1] * area / (v1 - v3).norm();
                    float hc = 2.0f * -bcoords[2] * area / (v1 - v2).norm();

                    if (ha > sqrt_2 || hb > sqrt_2 || hc > sqrt_2)
                        continue;

                    for (int c = 0; c < 3; ++c) {
                        iadjust_values->at(x, y, c) = math::interpolate(
                            adjust_values[i][c], adjust_values[i + 1][c], adjust_values[i + 2][c],
                            bcoords[0], bcoords[1], bcoords[2]);
                    }
                    validity_mask->at(x, y, 0) = 255;
                    blending_mask->at(x, y, 0) = 64;
                }
            }
        }
    }

    for (int i = 0; i < image->get_pixel_amount(); ++i) {
        if (validity_mask->at(i, 0) != 0){
            for (int c = 0; c < 3; ++c) {
                image->at(i, c) += iadjust_values->at(i, c);
            }
        } else {
            math::Vec3f color(0.0f, 0.0f, 0.0f);
            //DEBUG math::Vec3f color(1.0f, 0.0f, 1.0f);
            std::copy(color.begin(), color.end(), &image->at(i, 0));
        }
    }

    to_packed();
}

bool TexturePatch::valid_pixel(math::Vec2f pixel) const {
    float x = pixel[0];
    float y = pixel[1];

    float const height = static_cast<float>(get_height());
    float const width = static_cast<float>(get_width());

    bool valid = (0.0f <= x && x < width && 0.0f <= y && y < height);
    if (valid && validity_mask != NULL){
        /* Only pixel which can be correctly interpolated are valid. */
        float cx = std::max(0.0f, std::min(width - 1.0f, x));
        float cy = std::max(0.0f, std::min(height - 1.0f, y));
        int const floor_x = static_cast<int>(cx);
        int const floor_y = static_cast<int>(cy);
        int const floor_xp1 = std::min(floor_x + 1, get_width() - 1);
        int const floor_yp1 = std::min(floor_y + 1, get_height() - 1);

        float const w1 = cx - static_cast<float>(floor_x);
        float const w0 = 1.0f - w1;
        float const w3 = cy - static_cast<float>(floor_y);
        float const w2 = 1.0f - w3;

        valid = (w0 * w2 == 0.0f || validity_mask->at(floor_x, floor_y, 0) == 255) &&
                (w1 * w2 == 0.0f || validity_mask->at(floor_xp1, floor_y, 0) == 255) &&
                (w0 * w3 == 0.0f || validity_mask->at(floor_x, floor_yp1, 0) == 255) &&
                (w1 * w3 == 0.0f || validity_mask->at(floor_xp1, floor_yp1, 0) == 255);
    }

    return valid;
}

bool
TexturePatch::valid_pixel(math::Vec2i pixel) const {
    int const x = pixel[0];
    int const y = pixel[1];

    bool valid = (0 <= x && x < get_width() && 0 <= y && y < get_height());
    if (valid && validity_mask != NULL) {
        valid = validity_mask->at(x, y, 0) == 255;
    }

    return valid;
}

math::Vec3f
TexturePatch::get_pixel_value(math::Vec2f pixel) const {
    assert(valid_pixel(pixel));

    math::Vec3f color;
    if (image != NULL) {
        image->linear_at(pixel[0], pixel[1], *color);
        return color;
    }

    /* PATCH18: bilinear on the packed pixels, each unpacked first (read only, so several threads may read one patch) */
    float const width = static_cast<float>(get_width());
    float const height = static_cast<float>(get_height());
    float const x = std::max(0.0f, std::min(width - 1.0f, pixel[0]));
    float const y = std::max(0.0f, std::min(height - 1.0f, pixel[1]));
    int const floor_x = static_cast<int>(x);
    int const floor_y = static_cast<int>(y);
    int const floor_xp1 = std::min(floor_x + 1, get_width() - 1);
    int const floor_yp1 = std::min(floor_y + 1, get_height() - 1);
    float const w1 = x - static_cast<float>(floor_x);
    float const w0 = 1.0f - w1;
    float const w3 = y - static_cast<float>(floor_y);
    float const w2 = 1.0f - w3;
    for (int c = 0; c < 3; ++c) {
        float const v00 = unpack_value(packed->at(floor_x, floor_y, c));
        float const v10 = unpack_value(packed->at(floor_xp1, floor_y, c));
        float const v01 = unpack_value(packed->at(floor_x, floor_yp1, c));
        float const v11 = unpack_value(packed->at(floor_xp1, floor_yp1, c));
        color[c] = v00 * (w0 * w2) + v10 * (w1 * w2) + v01 * (w0 * w3) + v11 * (w1 * w3);
    }
    return color;
}

void
TexturePatch::set_pixel_value(math::Vec2i pixel, math::Vec3f color) {
    assert(blending_mask != NULL);
    assert(valid_pixel(pixel));

    to_float();

    std::copy(color.begin(), color.end(), &image->at(pixel[0], pixel[1], 0));
    blending_mask->at(pixel[0], pixel[1], 0) = 128;
}

void
TexturePatch::blend(mve::FloatImage::ConstPtr orig) {
    to_float();
    poisson_blend(orig, blending_mask, image, 1.0f);

    /* Invalidate all pixels outside the boundary. */
    for (int y = 0; y < blending_mask->height(); ++y) {
        for (int x = 0; x < blending_mask->width(); ++x) {
            if (blending_mask->at(x, y, 0) == 64) {
                validity_mask->at(x, y, 0) = 0;
            }
        }
    }
}

typedef std::vector<std::pair<int, int> > PixelVector;
typedef std::set<std::pair<int, int> > PixelSet;

void
TexturePatch::prepare_blending_mask(std::size_t strip_width){
    int const width = blending_mask->width();
    int const height = blending_mask->height();

    /* Calculate the set of valid pixels at the border of texture patch. */
    PixelSet valid_border_pixels;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (validity_mask->at(x, y, 0) == 0) continue;

            /* Valid border pixels need no invalid neighbours. */
            if (x == 0 || x == width - 1 || y == 0 || y == height - 1) {
                valid_border_pixels.insert(std::pair<int, int>(x, y));
                continue;
            }

            /* Check the direct neighbourhood of all invalid pixels. */
            for (int j = -1; j <= 1; ++j) {
                for (int i = -1; i <= 1; ++i) {
                    int nx = x + i;
                    int ny = y + j;
                    /* If the valid pixel has a invalid neighbour: */
                    if (validity_mask->at(nx, ny, 0) == 0) {
                        /* Add the pixel to the set of valid border pixels. */
                        valid_border_pixels.insert(std::pair<int, int>(x, y));
                    }
                }
            }
        }
    }

    mve::ByteImage::Ptr inner_pixel = validity_mask->duplicate();

    /* Iteratively erode all border pixels. */
    for (std::size_t i = 0; i < strip_width; ++i) {
        PixelVector new_invalid_pixels(valid_border_pixels.begin(), valid_border_pixels.end());
        PixelVector::iterator it;
        valid_border_pixels.clear();

        /* Mark the new invalid pixels invalid in the validity mask. */
        for (it = new_invalid_pixels.begin(); it != new_invalid_pixels.end(); ++it) {
             int x = it->first;
             int y = it->second;

             inner_pixel->at(x, y, 0) = 0;
        }

        /* Calculate the set of valid pixels at the border of the valid area. */
        for (it = new_invalid_pixels.begin(); it != new_invalid_pixels.end(); ++it) {
             int x = it->first;
             int y = it->second;

             for (int j = -1; j <= 1; j++){
                 for (int i = -1; i <= 1; i++){
                     int nx = x + i;
                     int ny = y + j;
                     if (0 <= nx && nx < width &&
                         0 <= ny && ny < height &&
                         inner_pixel->at(nx, ny, 0) == 255) {

                         valid_border_pixels.insert(std::pair<int, int>(nx, ny));
                     }
                 }
             }
        }
    }

    /* Sanitize blending mask. */
    for (int y = 1; y < height - 1; ++y) {
        for (int x = 1; x < width - 1; ++x) {
            if (blending_mask->at(x, y, 0) == 128)  {
                uint8_t n[] = {blending_mask->at(x - 1, y, 0),
                    blending_mask->at(x + 1, y, 0),
                    blending_mask->at(x, y - 1, 0),
                    blending_mask->at(x, y + 1, 0)
                };
                bool valid = true;
                for (uint8_t v : n) {
                    if (v == 255) continue;
                    valid = false;
                }
                if (valid) blending_mask->at(x, y, 0) = 255;
            }
        }
    }

    /* Mark all remaining pixels invalid in the blending_mask. */
    for (int i = 0; i < inner_pixel->get_pixel_amount(); ++i) {
        if (inner_pixel->at(i) == 255) blending_mask->at(i) = 0;
    }

    /* Mark all border pixels. */
    PixelSet::iterator it;
    for (it = valid_border_pixels.begin(); it != valid_border_pixels.end(); ++it) {
         int x = it->first;
         int y = it->second;

         blending_mask->at(x, y, 0) = 128;
    }
}
