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

/**
  * Class representing a texture patch.
  * Contains additionaly to the rectangular part of the TextureView
  * the faces which it textures and their relative texture coordinates.
  *
  * PATCH18: a patch cut from an 8-bit photo can keep its pixels as 8-bit (3 bytes a pixel instead of 12 as float). It is
  * turned into float only while its colours are adjusted (global and local seam leveling) and back to 8-bit afterwards;
  * reading a colour (get_pixel_value) works on the 8-bit pixels directly. All patches of a survey are held at the same
  * time until the texture atlases are made: as float that was most of the texturing memory (Alfonso Tabora, 60 ha:
  * about 115 GiB).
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
        /* PATCH18: the pixels as 8-bit while the patch is kept compact (then image is empty) */
        mve::ByteImage::Ptr bytes;
        /* PATCH18: the patch goes back to 8-bit after each colour adjustment */
        bool keep_bytes = false;
        mve::ByteImage::Ptr validity_mask;
        mve::ByteImage::Ptr blending_mask;

    public:
        /** Constructs a texture patch. */
        TexturePatch(int _label, std::vector<std::size_t> const & _faces,
            std::vector<math::Vec2f>  const & _texcoords, mve::FloatImage::Ptr _image);

        /** PATCH18: constructs a texture patch that keeps its pixels as 8-bit. */
        TexturePatch(int _label, std::vector<std::size_t> const & _faces,
            std::vector<math::Vec2f>  const & _texcoords, mve::ByteImage::Ptr _bytes);

        TexturePatch(TexturePatch const & texture_patch);

        static TexturePatch::Ptr create(TexturePatch::ConstPtr texture_patch);
        static TexturePatch::Ptr create(int label, std::vector<std::size_t> const & faces,
            std::vector<math::Vec2f> const & texcoords, mve::FloatImage::Ptr image);
        static TexturePatch::Ptr create(int label, std::vector<std::size_t> const & faces,
            std::vector<math::Vec2f> const & texcoords, mve::ByteImage::Ptr bytes);

        /** PATCH18: the patch keeps its pixels as 8-bit between colour adjustments. */
        bool keeps_bytes(void) const;
        /** PATCH18: the pixels as float (for a colour adjustment); nothing when they are already. */
        void to_float(void);
        /** PATCH18: the pixels back to 8-bit (rounded) when the patch keeps them so - unless a value lies past black or
          * white (a colour adjustment can push it there): then the patch stays float, as before PATCH18. */
        void to_bytes(void);
        /** PATCH18: the 8-bit pixels while the patch is compact, else nothing. */
        mve::ByteImage::ConstPtr get_byte_image(void) const;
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

        /** The float pixels; empty while the patch is compact (PATCH18), see get_byte_image. */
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
    return image != NULL ? image->width() : bytes->width();
}

inline int
TexturePatch::get_height(void) const {
    return image != NULL ? image->height() : bytes->height();
}

inline bool
TexturePatch::keeps_bytes(void) const {
    return keep_bytes;
}

inline mve::ByteImage::ConstPtr
TexturePatch::get_byte_image(void) const {
    return bytes;
}

inline std::size_t
TexturePatch::pixel_bytes(void) const {
    if (image != NULL) return image->get_byte_size();
    return bytes != NULL ? bytes->get_byte_size() : 0;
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
