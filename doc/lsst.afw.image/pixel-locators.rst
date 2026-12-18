.. cpp:namespace:: lsst::afw::image

.. _lsst.afw.image-pixel-locators:

#################################################
Accessing neighboring pixels with locators in C++
#################################################

:ref:`Iterators <lsst.afw.image-pixel-iterators>` provide access to an image, pixel by pixel.
You often want access to neighboring pixels (for example, to compute a gradient, or to smooth an image).
This tutorial shows how to do this with locators, using the problem of smoothing an image with this kernel:

.. code-block:: text

   1 2 1
   2 4 2
   1 2 1

All of the locators and their methods are listed in the :ref:`lsst.afw.image-pixel-access-reference`.

.. _lsst.afw.image-pixel-locators-image:

Image locators
==============

Start by including :file:`Image.h` and defining a namespace alias for clarity:

.. code-block:: cpp

   #include "lsst/geom.h"
   #include "lsst/afw/image/Image.h"

   namespace image = lsst::afw::image;
   using ImageT = image::Image<int>;

Declare an image, and set it to a ramp:

.. code-block:: cpp

   ImageT in(lsst::geom::Extent2I(10, 6));

   for (int y = 0; y != in.getHeight(); ++y) {
       for (ImageT::xy_locator ptr = in.xy_at(0, y), end = in.xy_at(in.getWidth(), y); ptr != end;
            ++ptr.x()) {
           *ptr = y;
       }
   }

That didn't gain us much, did it?
The code is a little messier than using an ``x_iterator``.
But now we can add code to calculate the smoothed image.
First make an output image, and copy the input pixels:

.. code-block:: cpp

   ImageT out(in.getDimensions());  // Make an output image the same size as the input image
   out.assign(in);

(We didn't need to copy all of them, just the ones around the edge that we won't smooth, but this is an easy way to do it.)

Now do the smoothing:

.. code-block:: cpp

   for (int y = 1; y != in.getHeight() - 1; ++y) {
       for (ImageT::xy_locator ptr = in.xy_at(1, y), end = in.xy_at(in.getWidth() - 1, y),
                               optr = out.xy_at(1, y);
            ptr != end; ++ptr.x(), ++optr.x()) {
           *optr = ptr(-1, -1) + 2 * ptr(0, -1) + ptr(1, -1) + 2 * ptr(-1, 0) + 4 * ptr(0, 0) +
                   2 * ptr(1, 0) + ptr(-1, 1) + 2 * ptr(0, 1) + ptr(1, 1);
       }
   }

(You don't really want to do this: not only is this kernel separable into ``1 2 1`` in first the x and then the y direction, but :ref:`lsst.afw.math <lsst.afw.math>` can do convolutions for you.)

Here's a faster way to do the same thing (the use of a ``std::shared_ptr`` is just for variety):

.. code-block:: cpp

   std::shared_ptr<ImageT> out2(new ImageT(in.getDimensions()));
   out2->assign(in);

   using xy_loc = ImageT::const_xy_locator;

   for (int y = 1; y != in.getHeight() - 1; ++y) {
       // "dot" means "cursor location" in emacs
       xy_loc dot = in.xy_at(1, y), end = in.xy_at(in.getWidth() - 1, y);

       xy_loc::cached_location_t nw = dot.cache_location(-1, -1);
       xy_loc::cached_location_t n = dot.cache_location(0, -1);
       xy_loc::cached_location_t ne = dot.cache_location(1, -1);
       xy_loc::cached_location_t w = dot.cache_location(-1, 0);
       xy_loc::cached_location_t c = dot.cache_location(0, 0);
       xy_loc::cached_location_t e = dot.cache_location(1, 0);
       xy_loc::cached_location_t sw = dot.cache_location(-1, 1);
       xy_loc::cached_location_t s = dot.cache_location(0, 1);
       xy_loc::cached_location_t se = dot.cache_location(1, 1);

       for (ImageT::x_iterator optr = out2->row_begin(y) + 1; dot != end; ++dot.x(), ++optr) {
           *optr = dot[nw] + 2 * dot[n] + dot[ne] + 2 * dot[w] + 4 * dot[c] + 2 * dot[e] + dot[sw] +
                   2 * dot[s] + dot[se];
       }
   }

The ``xy_loc::cached_location_t`` variables remember relative positions.

We can rewrite this to move setting ``nw``, ``se``, and so on, out of the loop:

.. code-block:: cpp

   xy_loc pix11 = in.xy_at(1, 1);

   xy_loc::cached_location_t nw = pix11.cache_location(-1, -1);
   xy_loc::cached_location_t n = pix11.cache_location(0, -1);
   xy_loc::cached_location_t ne = pix11.cache_location(1, -1);
   xy_loc::cached_location_t w = pix11.cache_location(-1, 0);
   xy_loc::cached_location_t c = pix11.cache_location(0, 0);
   xy_loc::cached_location_t e = pix11.cache_location(1, 0);
   xy_loc::cached_location_t sw = pix11.cache_location(-1, 1);
   xy_loc::cached_location_t s = pix11.cache_location(0, 1);
   xy_loc::cached_location_t se = pix11.cache_location(1, 1);

   for (int y = 1; y != in.getHeight() - 1; ++y) {
       // "dot" means "cursor location" in emacs
       xy_loc dot = in.xy_at(1, y), end = in.xy_at(in.getWidth() - 1, y);

       for (ImageT::x_iterator optr = out2->row_begin(y) + 1; dot != end; ++dot.x(), ++optr) {
           *optr = dot[nw] + 2 * dot[n] + dot[ne] + 2 * dot[w] + 4 * dot[c] + 2 * dot[e] + dot[sw] +
                   2 * dot[s] + dot[se];
       }
   }

You may have noticed that the kernel isn't normalized.
We could change the coefficients, but that would slow things down for integer images (such as the one here).
Instead, we can normalize after the fact, by making an image that shares pixels with the central part of ``out2``, and manipulating it with the overloaded ``operator/=``:

.. code-block:: cpp

   {
       ImageT center = ImageT(
               *out2,
               lsst::geom::Box2I(lsst::geom::Point2I(1, 1), in.getDimensions() - lsst::geom::Extent2I(2)),
               image::LOCAL);
       center /= 16;
   }

You can use the iterator embedded in the locator directly if you really want to, for example to clear ``in``:

.. code-block:: cpp

   for (int y = 0; y != in.getHeight(); ++y) {
       for (ImageT::xy_x_iterator ptr = in.xy_at(0, y).x(), end = in.xy_at(in.getWidth(), y).x(); ptr != end;
            ++ptr) {
           *ptr = 0;
       }
   }

The iterator is called ``xy_x_iterator``, not ``x_iterator``, for consistency with :cpp:class:`MaskedImage`.

Finally, write the output files:

.. code-block:: cpp

   out.writeFits("foo.fits");
   out2->writeFits("foo2.fits");

.. _lsst.afw.image-pixel-locators-masked:

MaskedImage locators
====================

The locators of :cpp:class:`MaskedImage` work in the same way.
Apart from the included header and the image type:

.. code-block:: cpp

   #include "lsst/afw/image/MaskedImage.h"

   using ImageT = image::MaskedImage<int>;

the only difference in the example above is the pixel value that's assigned when the image is set to a ramp, which has an image value, a mask value, and a variance value:

.. code-block:: cpp

   for (int y = 0; y != in.getHeight(); ++y) {
       for (ImageT::xy_locator ptr = in.xy_at(0, y), end = in.xy_at(in.getWidth(), y); ptr != end;
            ++ptr.x()) {
           *ptr = ImageT::Pixel(y, 0x1, 10);
       }
   }

The ``xy_x_iterator`` of a :cpp:class:`MaskedImage` locator isn't quite the same as an ``x_iterator``, because it has to move the underlying ``xy_locator``.
