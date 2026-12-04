/*
 * Copyright (C) 2015, Nils Moehrle
 * TU Darmstadt - Graphics, Capture and Massively Parallel Computing
 * All rights reserved.
 *
 * This software may be modified and distributed under the terms
 * of the BSD 3-Clause license. See the LICENSE.txt file for details.
 */

#ifndef TEX_TEXTUREPATCH_HEADER
#define TEX_TEXTUREPATCH_HEADER

#include <vector>

#include <math/vector.h>
#include <mve/mesh.h>

#include "tri.h"
#include "poisson_blending.h"

int const texture_patch_border = 1;

/** PATCH18: why a patch could not be packed (to_packed): its values outside the packed range. */
struct PackRefusal {
    std::size_t below = 0;      /* values below -0.5 */
    std::size_t above = 0;      /* values above 1.5 */
    std::size_t not_a_number = 0;
    float lowest = 0.0f;        /* of the numbers */
    float highest = 0.0f;
    /* where the values outside the range (or not a number) lie, by the patch's masks: inside a face (the blending mask
     * 255, or 128 where local seam leveling set a seam pixel), in the ring of one pixel around the faces (blending mask
     * 64, colour extrapolated from the face; local seam leveling makes it invalid), or elsewhere (outside both) */
    std::size_t in_face = 0;
    std::size_t in_ring = 0;
    std::size_t elsewhere = 0;
    bool number_in_face = false;    /* a number outside the range lies inside a face: then these two are set */
    float lowest_in_face = 0.0f;
    float highest_in_face = 0.0f;
    /* PATCH18 v3: the values outside the range that do not lie inside a face (in the ring or elsewhere) are clamped
     * into it when the patch is packed: on Pityer every value outside the range lay in the ring of one pixel around
     * the faces (from -1579 to 1463, a colour adjustment extrapolated far past a sliver face), none inside a face, and
     * these few thousand values kept about half of all pixels float. Only a value inside a face, or not a number, keeps
     * the patch float now. */
    std::size_t clamped = 0;
    bool refused(void) const { return not_a_number > 0 || in_face > 0; }
};

/**
  * Class representing a texture patch.
  * Contains additionaly to the rectangular part of the TextureView
  * the faces which it textures and their relative texture coordinates.
  *
  * PATCH18: a patch cut from an 8-bit photo keeps its pixels packed as 16-bit numbers (6 bytes a pixel instead of 12 as
  * float): 65,536 steps from -0.5 to 1.5, so a colour adjustment may push a value past black or white (it is clipped only
  * in the atlas, as before) and the steps (0.00003) are about 1/130 of an 8-bit step. It is turned into float only while
  * its colours are adjusted (global and local seam leveling) and packed again afterwards; reading a colour
  * (get_pixel_value) works on the packed pixels directly. All patches of a survey are held at the same time until the
  * texture atlases are made: as float that was most of the texturing memory (Alfonso Tabora, 60 ha: about 115 GiB).
  * A first version kept 8-bit and left a patch float once a value lay past black or white: on Pityer that was almost
  * every large patch after global seam leveling (3.23 of 3.30 GiB stayed float), so it saved nothing.
  */
class TexturePatch {
    public:
        typedef std::shared_ptr<TexturePatch> Ptr;
        typedef std::shared_ptr<const TexturePatch> ConstPtr;
        typedef std::vector<std::size_t> Faces;
        typedef std::vector<math::Vec2f> Texcoords;

    private:
        int label;
        Faces faces;
        Texcoords texcoords;
        mve::FloatImage::Ptr image;
        /* PATCH18: the pixels packed as 16-bit while the patch is compact (then image is empty) */
        mve::RawImage::Ptr packed;
        /* PATCH18: the patch is packed again after each colour adjustment */
        bool keep_packed = false;
        /* PATCH18: why the last to_packed left it float (nothing refused when it was packed) */
        PackRefusal refusal;
        mve::ByteImage::Ptr validity_mask;
        mve::ByteImage::Ptr blending_mask;

    public:
        /** Constructs a texture patch. */
        TexturePatch(int _label, std::vector<std::size_t> const & _faces,
            std::vector<math::Vec2f>  const & _texcoords, mve::FloatImage::Ptr _image);

        /** PATCH18: constructs a texture patch from the pixels of an 8-bit photo, kept packed as 16-bit. */
        TexturePatch(int _label, std::vector<std::size_t> const & _faces,
            std::vector<math::Vec2f>  const & _texcoords, mve::ByteImage::Ptr _bytes);

        TexturePatch(TexturePatch const & texture_patch);

        static TexturePatch::Ptr create(TexturePatch::ConstPtr texture_patch);
        static TexturePatch::Ptr create(int label, std::vector<std::size_t> const & faces,
            std::vector<math::Vec2f> const & texcoords, mve::FloatImage::Ptr image);
        static TexturePatch::Ptr create(int label, std::vector<std::size_t> const & faces,
            std::vector<math::Vec2f> const & texcoords, mve::ByteImage::Ptr bytes);

        /** PATCH18: the patch keeps its pixels packed between colour adjustments. */
        bool keeps_packed(void) const;
        /** PATCH18: the pixels as float (for a colour adjustment); nothing when they are already. */
        void to_float(void);
        /** PATCH18: the pixels packed again when the patch keeps them so - unless a value lies beyond -0.5 .. 1.5 (never
          * seen): then the patch stays float, as before PATCH18. */
        void to_packed(void);
        /** PATCH18: why the last to_packed left the patch float (refused() is false when it was packed or never tried). */
        PackRefusal const & get_pack_refusal(void) const { return refusal; }
        /** PATCH18: the packed pixels while the patch is compact, else nothing. */
        mve::RawImage::ConstPtr get_packed_image(void) const;
        /** PATCH18: the 8-bit pixels the texture atlas takes: what float_to_byte_image(image, 0, 1) makes of the float
          * pixels (clipped to black and white, rounded); for a float patch as well. */
        mve::ByteImage::Ptr atlas_bytes(void) const;
        /** PATCH18: the bytes the pixels take now. */
        std::size_t pixel_bytes(void) const;

        TexturePatch::Ptr duplicate(void);

        /** Adjust the image colors and update validity mask. */
        void adjust_colors(std::vector<math::Vec3f> const & adjust_values);

        math::Vec3f get_pixel_value(math::Vec2f pixel) const;
        void set_pixel_value(math::Vec2i pixel, math::Vec3f color);

        bool valid_pixel(math::Vec2i pixel) const;
        bool valid_pixel(math::Vec2f pixel) const;

        std::vector<std::size_t> & get_faces(void);
        std::vector<std::size_t> const & get_faces(void) const;
        std::vector<math::Vec2f> & get_texcoords(void);
        std::vector<math::Vec2f> const & get_texcoords(void) const;

        /** The pixels as float (PATCH18: a compact patch is turned into float first). */
        mve::FloatImage::Ptr get_image(void);

        /** The float pixels; empty while the patch is compact (PATCH18), see get_packed_image. */
        mve::FloatImage::ConstPtr get_image(void) const;
        mve::ByteImage::ConstPtr get_validity_mask(void) const;
        mve::ByteImage::ConstPtr get_blending_mask(void) const;

        std::pair<float, float> get_min_max(void) const;

        void release_blending_mask(void);
        void prepare_blending_mask(std::size_t strip_width);

        void erode_validity_mask(void);

        void blend(mve::FloatImage::ConstPtr orig);

        int get_label(void) const;
        int get_width(void) const;
        int get_height(void) const;
        int get_size(void) const;
};

inline TexturePatch::Ptr
TexturePatch::create(TexturePatch::ConstPtr texture_patch) {
    return std::make_shared<TexturePatch>(*texture_patch);
}

inline TexturePatch::Ptr
TexturePatch::create(int label, std::vector<std::size_t> const & faces,
    std::vector<math::Vec2f>  const & texcoords, mve::FloatImage::Ptr image) {
    return std::make_shared<TexturePatch>(label, faces, texcoords, image);
}

inline TexturePatch::Ptr
TexturePatch::create(int label, std::vector<std::size_t> const & faces,
    std::vector<math::Vec2f>  const & texcoords, mve::ByteImage::Ptr bytes) {
    return std::make_shared<TexturePatch>(label, faces, texcoords, bytes);
}

inline TexturePatch::Ptr
TexturePatch::duplicate(void) {
    return Ptr(new TexturePatch(*this));
}

inline int
TexturePatch::get_label(void) const {
    return label;
}

inline int
TexturePatch::get_width(void) const {
    return image != NULL ? image->width() : packed->width();
}

inline int
TexturePatch::get_height(void) const {
    return image != NULL ? image->height() : packed->height();
}

inline bool
TexturePatch::keeps_packed(void) const {
    return keep_packed;
}

inline mve::RawImage::ConstPtr
TexturePatch::get_packed_image(void) const {
    return packed;
}

inline std::size_t
TexturePatch::pixel_bytes(void) const {
    if (image != NULL) return image->get_byte_size();
    return packed != NULL ? packed->get_byte_size() : 0;
}

inline mve::FloatImage::Ptr
TexturePatch::get_image(void) {
    to_float();
    return image;
}

inline mve::FloatImage::ConstPtr
TexturePatch::get_image(void) const {
    return image;
}

inline mve::ByteImage::ConstPtr
TexturePatch::get_validity_mask(void) const {
    return validity_mask;
}

inline mve::ByteImage::ConstPtr
TexturePatch::get_blending_mask(void) const {
    assert(blending_mask != NULL);
    return blending_mask;
}

inline void
TexturePatch::release_blending_mask(void) {
    assert(blending_mask != NULL);
    blending_mask.reset();
}

inline std::vector<math::Vec2f> &
TexturePatch::get_texcoords(void) {
    return texcoords;
}

inline std::vector<std::size_t> &
TexturePatch::get_faces(void) {
    return faces;
}

inline std::vector<math::Vec2f> const &
TexturePatch::get_texcoords(void) const {
    return texcoords;
}

inline std::vector<std::size_t> const &
TexturePatch::get_faces(void) const {
    return faces;
}

inline int
TexturePatch::get_size(void) const {
    return get_width() * get_height();
}

#endif /* TEX_TEXTUREPATCH_HEADER */
