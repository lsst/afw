.. cpp:namespace:: lsst::afw::image

.. _lsst.afw.image-image-algorithms:

########################################
Applying a function to each pixel in C++
########################################

The algorithms on this page require including :file:`lsst/afw/image/ImageAlgorithm.h`, and are in the ``lsst::afw::image`` namespace.

``for_each_pixel`` processes each pixel of an :cpp:class:`Image`, in a similar way to ``std::for_each``.
The name doesn't follow the LSST C++ guidelines, to conform to the spirit of the STL.
There are variants of ``for_each_pixel`` that set a pixel to the value of a function, to a function of its value, or to a function of its value and of the value of a pixel of a second image.
The operation is selected by requiring the functor to inherit from a class such as :cpp:struct:`pixelOp0` or :cpp:struct:`pixelOp1XY`, each of which is a ``std::function`` with a virtual ``operator()`` added.

``for_each_pixel(Image<LhsT> &lhs, pixelOp0<LhsT> const& func)``
   Set each pixel in ``lhs`` to the value of ``func()``.
``for_each_pixel(Image<LhsT> &lhs, pixelOp1<LhsT> const& func)``
   Set each pixel in ``lhs`` to the value of ``func(lhs)``.
``for_each_pixel(Image<LhsT> &lhs, pixelOp1XY<LhsT> const& func)``
   Set each pixel in ``lhs`` to the value of ``func(x, y, lhs)``.
``for_each_pixel(Image<LhsT> &lhs, Image<RhsT> const& rhs, pixelOp1<RhsT> const& func)``
   Set each pixel in ``lhs`` to the value of ``func(rhs)``.
``for_each_pixel(Image<LhsT> &lhs, Image<RhsT> const& rhs, pixelOp2<LhsT, RhsT> const& func)``
   Set each pixel in ``lhs`` to the value of ``func(lhs, rhs)``.
``for_each_pixel(Image<LhsT> &lhs, Image<RhsT> const& rhs, pixelOp2XY<LhsT, RhsT> const& func)``
   Set each pixel in ``lhs`` to the value of ``func(x, y, lhs, rhs)``.

.. _lsst.afw.image-image-algorithms-example:

Example of using for_each_pixel
===============================

Include the needed header files, and define a namespace alias:

.. code-block:: cpp

   #include <iostream>
   #include <cmath>
   #include "lsst/geom/Extent.h"
   #include "lsst/afw/image/Image.h"
   #include "lsst/afw/image/ImageAlgorithm.h"

   namespace afwImage = lsst::afw::image;

Here's the simplest possible functor, which sets each pixel to 0.
Note that ``operator()`` is declared ``const``, as these functors are passed by (``const``) reference:

.. code-block:: cpp

   template <typename T>
   struct erase : public afwImage::pixelOp0<T> {
       T operator()() const override { return 0; }
   };

This one's a bit more interesting.
It saves a value in its constructor, and sets each pixel to it.
It's analogous to ``std::fill``, but if it were called ``fill``, the compiler would complain about an ambiguity after ``using namespace std;``, so it's simpler to use a different name:

.. code-block:: cpp

   template <typename T>
   struct setVal : public afwImage::pixelOp0<T> {
       setVal(T val) : _val(val) {}
       T operator()() const override { return _val; }

   private:
       T _val;
   };

Here are examples of :cpp:struct:`pixelOp1` and :cpp:struct:`pixelOp2`:

.. code-block:: cpp

   template <typename T>
   struct addOne : public afwImage::pixelOp1<T> {
       T operator()(T val) const override { return val + 1; }
   };

   template <typename T1, typename T2>
   struct divide : public afwImage::pixelOp2<T1, T2> {
       T1 operator()(T1 lhs, T2 rhs) const override { return lhs / rhs; }
   };

This functor adds a Gaussian to an image:

.. code-block:: cpp

   template <typename T>
   struct Gaussian : public afwImage::pixelOp1XY<T> {
       Gaussian(float a, float xc, float yc, float alpha) : _a(a), _xc(xc), _yc(yc), _alpha(alpha) {}
       T operator()(int x, int y, T val) const override {
           float const dx = x - _xc;
           float const dy = y - _yc;
           return val + _a * ::exp(-(dx * dx + dy * dy) / (2 * _alpha * _alpha));
       }

   private:
       float _a, _xc, _yc, _alpha;
   };

Declare a couple of images to play with:

.. code-block:: cpp

   afwImage::Image<float> img1(lsst::geom::Extent2I(10, 6));
   afwImage::Image<int> img2(img1.getDimensions());

Apply ``erase`` to each pixel in ``img1``, ``setVal`` to each pixel in ``img2``, add 1 to each pixel in ``img1``, set ``img1 = img2 + 1``, and finally ``img1 /= img2``:

.. code-block:: cpp

   // Set img1 to 0 (actually, the constructor already did this)
   afwImage::for_each_pixel(img1, erase<float>());

   // Set img2 to 10
   afwImage::for_each_pixel(img2, setVal<int>(10));
   std::cout << img1(0, 0) << " " << img2(0, 0) << std::endl;

   // Set img1 += 1
   afwImage::for_each_pixel(img1, addOne<float>());
   std::cout << img1(0, 0) << " " << img2(0, 0) << std::endl;

   // Set img1 = img2 + 1
   afwImage::for_each_pixel(img1, img2, addOne<int>());
   std::cout << img1(0, 0) << " " << img2(0, 0) << std::endl;

   // Set img1 = 10, img2 = 3, then img1 /= img2
   afwImage::for_each_pixel(img1, setVal<float>(10));
   afwImage::for_each_pixel(img2, setVal<int>(3));

   afwImage::for_each_pixel(img1, img2, divide<float, int>());
   std::cout << img1(0, 0) << " " << img2(0, 0) << std::endl;

Add a Gaussian to the image, centered at ``(xc, yc)`` and with a central intensity of 1000:

.. code-block:: cpp

   float const peak = 1000.0;  // peak value
   float const xc = 5.0;       // center of Gaussian
   float const yc = 3.0;       //
   float const alpha = 1.5;    // "sigma" for Gaussian

   afwImage::for_each_pixel(img1, setVal<float>(10));
   afwImage::for_each_pixel(img1, Gaussian<float>(peak, xc, yc, alpha));
   std::cout << img1(0, 0) << " " << img1(xc, yc) << std::endl;
