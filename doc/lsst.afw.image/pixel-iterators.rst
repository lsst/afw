.. cpp:namespace:: lsst::afw::image

.. _lsst.afw.image-pixel-iterators:

##########################################
Iterating over the pixels of images in C++
##########################################

This tutorial shows the C++ iterators of :cpp:class:`Image` and :cpp:class:`MaskedImage`.
The iterators of :cpp:class:`MaskedImage` work almost identically to the ones of :cpp:class:`Image`, the main difference being how pixel values are set (see :ref:`lsst.afw.image-pixel-iterators-masked`).
If you need access to nearby pixels, see :ref:`lsst.afw.image-pixel-locators`.
All of the iterators and their methods are listed in the :ref:`lsst.afw.image-pixel-access-reference`.

.. _lsst.afw.image-pixel-iterators-image:

Image iterators
===============

Start by including the necessary headers (if you use many image modules, you may prefer to include :file:`lsst/afw/image.h`), and declare the image type:

.. code-block:: cpp

   #include "lsst/geom.h"
   #include "lsst/afw/image/Image.h"

   namespace afwImage = lsst::afw::image;
   using ImageT = afwImage::Image<int>;

Only specific pixel types are supported; see the explicit instantiations at the end of :file:`src/image/Image.cc` in afw for the list of available types.

Declare an image (its pixels aren't initialized yet), and initialize all pixels to a given value:

.. code-block:: cpp

   ImageT img(lsst::geom::Extent2I(10, 6));
   img = 100;

Alternatively, you can specify an initial value in the constructor:

.. code-block:: cpp

   ImageT img2(img.getDimensions(), 100.0);

Here is a common and efficient way to set all the pixels of the image.
Note that the end condition is only computed once, for efficiency:

.. code-block:: cpp

   for (int y = 0; y != img.getHeight(); ++y) {
       for (ImageT::x_iterator ptr = img.row_begin(y), end = img.row_end(y); ptr != end; ++ptr) {
           *ptr = 100;
       }
   }

It's probably slower to compute the end condition each time, as is done here:

.. code-block:: cpp

   for (int y = 0; y != img.getHeight(); ++y) {
       for (ImageT::x_iterator ptr = img.row_begin(y); ptr != img.row_end(y); ++ptr) {
           *ptr = 100;
       }
   }

STL-compliant iterators are available.
However, they aren't very efficient, because the image data may not be contiguous, so these iterators must test for the end of the row on every increment.
(The pixels of a row are guaranteed to be contiguous.)

.. code-block:: cpp

   // iterator
   for (ImageT::iterator ptr = img.begin(), end = img.end(); ptr != end; ++ptr) {
       *ptr = 100;
   }
   // reverse_iterator
   for (ImageT::reverse_iterator ptr = img.rbegin(), end = img.rend(); ptr != end; ++ptr) {
       *ptr = 100;
   }
   // A different way of choosing begin() for use with (inefficient) iterator
   for (ImageT::iterator ptr = img.at(0, 0), end = img.end(); ptr != end; ++ptr) {
       *ptr = 100;
   }

There is one efficient STL-compliant iterator, ``fast_iterator``, but it only works for contiguous images (such as newly allocated images).
If you use it on a subimage, an exception is thrown.

.. code-block:: cpp

   for (ImageT::fast_iterator ptr = img.begin(true), end = img.end(true); ptr != end; ++ptr) {
       *ptr = 100;
   }

It's possible to traverse the image by columns instead of by rows, but because the data is row-contiguous, this has awful consequences for cache performance:

.. code-block:: cpp

   for (int x = 0; x != img.getWidth(); ++x) {
       for (ImageT::y_iterator ptr = img.col_begin(x), end = img.col_end(x); ptr != end; ++ptr) {
           *ptr = 100;
       }
   }

If you must traverse the image by columns, then consider doing it in batches to improve the cache performance, as shown here:

.. code-block:: cpp

   int x = 0;
   for (; x != img.getWidth() % 4; ++x) {
       for (ImageT::y_iterator ptr = img.col_begin(x), end = img.col_end(x); ptr != end; ++ptr) {
           *ptr = 100;
       }
   }
   for (; x != img.getWidth(); x += 4) {
       for (ImageT::y_iterator ptr0 = img.col_begin(x + 0), end0 = img.col_end(x + 0),
                               ptr1 = img.col_begin(x + 1), ptr2 = img.col_begin(x + 2),
                               ptr3 = img.col_begin(x + 3);
            ptr0 != end0; ++ptr0, ++ptr1, ++ptr2, ++ptr3) {
           *ptr0 = *ptr1 = *ptr2 = *ptr3 = 100;
       }
   }

Finally, save the image to disk:

.. code-block:: cpp

   img.writeFits("foo.fits");

.. _lsst.afw.image-pixel-iterators-masked:

MaskedImage iterators
=====================

The iterators of :cpp:class:`MaskedImage` are used in the same way, but a pixel of a :cpp:class:`MaskedImage` has an image value, a mask value, and a variance value:

.. code-block:: cpp

   #include "lsst/geom.h"
   #include "lsst/afw/image/MaskedImage.h"

   namespace afwImage = lsst::afw::image;
   using ImageT = afwImage::MaskedImage<int>;

   ImageT img(lsst::geom::Extent2I(10, 6));

   // Initialize all pixels to a given value.
   img = ImageT::Pixel(100, 0x1, 10);

   for (int y = 0; y != img.getHeight(); ++y) {
       for (ImageT::x_iterator ptr = img.row_begin(y), end = img.row_end(y); ptr != end; ++ptr) {
           *ptr = ImageT::Pixel(100, 0x1, 10);

           // Or, if you prefer, you may set the image, mask, and variance separately with no loss of speed
           ptr.image() = 100;
           ptr.mask() = 0x1;
           ptr.variance() = 10;
       }
   }

All the other iterators shown above (``iterator``, ``reverse_iterator``, ``fast_iterator``, and ``y_iterator``) are also available, and are assigned ``ImageT::Pixel`` values in the same way.
