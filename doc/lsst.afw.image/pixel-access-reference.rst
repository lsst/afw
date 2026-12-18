.. cpp:namespace:: lsst::afw::image

.. _lsst.afw.image-pixel-access-reference:

#####################################
Pixel access reference for C++ images
#####################################

Image pixels may be accessed with iterators or locators: iterators are simpler if you want single-pixel access, while locators give you access to a pixel's neighbors.
See the tutorials on :ref:`iterators <lsst.afw.image-pixel-iterators>` and :ref:`locators <lsst.afw.image-pixel-locators>`.

In the case of :cpp:class:`MaskedImage`, the user-visible ``iterator`` and ``locator`` types (and their ``const`` variants) are derived from :cpp:class:`MaskedImage::MaskedImageIteratorBase` and :cpp:class:`MaskedImage::MaskedImageLocatorBase`; this page refers to these base classes.

The iterators and locators of :cpp:class:`ImageBase` are types of the `Boost.GIL <https://www.boost.org/doc/libs/release/libs/gil/>`_ library, so they aren't documented in the C++ API reference; their interfaces are described in :ref:`lsst.afw.image-pixel-access-reference-image-iterator` and :ref:`lsst.afw.image-pixel-access-reference-image-locator` below.

.. _lsst.afw.image-pixel-access-reference-iterators:

Iterators
=========

You can use an STL-compliant ``iterator`` to access the pixels:

- ``ImageBase::begin() const``, ``ImageBase::end() const``
- ``MaskedImage::begin() const``, ``MaskedImage::end() const``
- ``ImageBase::rbegin() const``, ``ImageBase::rend() const``
- ``MaskedImage::rbegin() const``, ``MaskedImage::rend() const``
- ``ImageBase::at(int x, int y) const``
- ``MaskedImage::at(int x, int y) const``

These iterators aren't the most efficient way to access all the pixels of an image, as the pixels may not be contiguous in memory, so a test for the end of the row is needed after every pixel (the pixels of a *row* are guaranteed to be contiguous).
The exceptions are the ``begin(bool)`` and ``end(bool)`` pairs, which are only valid for contiguous images (they throw an exception if the image isn't contiguous), but are the fastest way to traverse an image if they're available:

- ``ImageBase::begin(bool) const``, ``ImageBase::end(bool) const``
- ``MaskedImage::begin(bool) const``, ``MaskedImage::end(bool) const``

Note that they return a ``fast_iterator`` (an ``x_iterator``), not an ``iterator``.

Incrementing an ``x_iterator`` moves it across the row:

- ``ImageBase::row_begin(int y) const``, ``ImageBase::row_end(int y) const``
- ``MaskedImage::row_begin(int y) const``, ``MaskedImage::row_end(int y) const``
- ``ImageBase::x_at(int x, int y) const``
- ``MaskedImage::x_at(int x, int y) const``

Incrementing a ``y_iterator`` moves it up the column:

- ``ImageBase::col_begin(int x) const``, ``ImageBase::col_end(int x) const``
- ``MaskedImage::col_begin(int x) const``, ``MaskedImage::col_end(int x) const``
- ``ImageBase::y_at(int x, int y) const``
- ``MaskedImage::y_at(int x, int y) const``

Iterators can be dereferenced (``operator*()``), advanced (``operator++()``, ``operator++(int)``, ``operator+=(std::ptrdiff_t delta)``, and ``operator-=(std::ptrdiff_t delta)``), and compared (``operator==``, ``operator!=``, and ``operator<``).

Additionally, :cpp:class:`MaskedImage` iterators have the ``image()``, ``mask()``, and ``variance()`` methods, which return references to the image, mask, and variance values of the pixel.

.. _lsst.afw.image-pixel-access-reference-locators:

Locators
========

Locators are more flexible than iterators, and let you manipulate regions of an image.

Locators may be created with:

- ``ImageBase::xy_at(int x, int y) const``
- ``MaskedImage::xy_at(int x, int y) const``

and dereferenced with ``operator*()``, or with ``operator()(int x, int y)`` to access the pixel offset by ``(x, y)`` from the locator.

``x()`` and ``y()`` return an x- or y-iterator that may be dereferenced or incremented.
Incrementing these iterators moves the underlying locator, so ``++locator.x()`` is the standard way to advance a locator.
:cpp:class:`MaskedImage` locator iterators also have the ``image()``, ``mask()``, and ``variance()`` methods.

A locator may also be advanced (or moved back) directly:

- ``ImageBase::operator+=(xy_locator& loc, pair2I const& off)``
- ``ImageBase::operator+=(const_xy_locator& loc, pair2I const& off)``
- ``ImageBase::operator-=(xy_locator& loc, pair2I const& off)``
- ``ImageBase::operator-=(const_xy_locator& loc, pair2I const& off)``
- ``MaskedImage::MaskedImageLocatorBase::operator+=(pair2I const& off)``

Relative locations can be saved with ``cache_location(int x, int y)``, which returns a ``cached_location_t``, and used with ``operator[](cached_location_t const&)``.
:cpp:class:`MaskedImage` locators also have ``image(cached_location_t const&)``, ``mask(cached_location_t const&)``, and ``variance(cached_location_t const&)`` methods (note that these are function calls, as opposed to ``operator[]``).

.. _lsst.afw.image-pixel-access-reference-image-iterator:

The interface of image iterators
================================

The iterators of :cpp:class:`ImageBase` have this interface (``Pixel`` is the pixel type of the image):

``Pixel& operator*()``
   Dereference the iterator, returning a reference to a pixel.
``void operator++()``, ``void operator++(int)``
   Advance the iterator (prefix and postfix).
``void operator+=(std::ptrdiff_t delta)``, ``void operator-=(std::ptrdiff_t delta)``
   Move the iterator by ``delta`` pixels.
``bool operator==(iterator const& rhs)``, ``bool operator!=(iterator const& rhs)``, ``bool operator<(iterator const& rhs)``
   Compare two iterators.

.. _lsst.afw.image-pixel-access-reference-image-locator:

The interface of image locators
===============================

The locators of :cpp:class:`ImageBase` have this interface:

``Pixel& operator*()``
   Dereference the locator, returning a reference to a pixel.
``Pixel& operator()(int x, int y)``
   Dereference the pixel offset by ``(x, y)`` from the locator, returning a reference to it.
   As a locator ``ptr`` is moved through the image, expressions such as ``ptr(-1, -1)`` can be used to examine or set neighboring pixels.
``xy_x_iterator x()``, ``xy_y_iterator y()``
   Return an iterator that moves the locator in x or y.
   These iterators can be dereferenced (``operator*()``) and advanced (``operator++()`` and ``operator++(int)``).
``cached_location_t cache_location(int x, int y)``
   Store a relative location for faster repeated access.
``Pixel& operator[](cached_location_t const&)``
   Dereference a ``cached_location_t``, returning a reference to a pixel.
