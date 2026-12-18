.. py:currentmodule:: lsst.afw.image

.. cpp:namespace:: lsst::afw::image

.. _lsst.afw.image-image-classes:

#############
Image classes
#############

2-dimensional images are represented by a set of class templates, all of which are ultimately derived from :cpp:class:`ImageBase`:

:cpp:class:`Image`
   An image of an arithmetic type (for example ``std::uint16_t``, ``int``, or ``float``).
:cpp:class:`Mask`
   An image that represents a set of bit planes (see :ref:`lsst.afw.image-mask-planes`).
:cpp:class:`DecoratedImage`
   An :cpp:class:`Image` that has associated metadata (for example from a FITS header).
:cpp:class:`MaskedImage`
   A combination of an :cpp:class:`Image`, a :cpp:class:`Mask`, and an :cpp:class:`Image` that gives the per-pixel variance.
:cpp:class:`Exposure`
   A :cpp:class:`MaskedImage` with additional information, such as a :cpp:class:`WCS <lsst::afw::geom::SkyWcs>`, a PSF, and a photometric calibration.

In Python, these class templates are wrapped as classes with a suffix for the pixel type, such as `ImageF` and `MaskedImageF`; see :ref:`lsst.afw.image-indexing-conventions` for how to index them in Python.
Images can be displayed with `lsst.afw.display` (see :ref:`lsst.afw.display-using`).

.. _lsst.afw.image-image-classes-pixel-access:

Accessing pixels in C++
=======================

In C++, image pixels may be accessed with iterators or locators: iterators are simpler if you want to access a single pixel at a time, while locators give you access to a pixel's neighbors.
These tutorials are available:

- :ref:`lsst.afw.image-pixel-iterators`, including :cpp:class:`MaskedImage` iterators.
- :ref:`lsst.afw.image-pixel-locators`, including :cpp:class:`MaskedImage` locators.

See also the :ref:`lsst.afw.image-pixel-access-reference`.
LSST image access is modeled after the `Boost.GIL <https://www.boost.org/doc/libs/release/libs/gil/>`_ image interface.

There are also some algorithms, analogous to those of the C++ ``<algorithm>`` header, that apply a function to each pixel of an image; see :ref:`lsst.afw.image-image-algorithms`.

.. _lsst.afw.image-image-classes-io:

Reading and writing images
==========================

:cpp:class:`Image`, :cpp:class:`Mask`, and :cpp:class:`MaskedImage` objects are read from FITS files with their constructors that take a file name, for example:

.. code-block:: cpp

   Image<float> image(fileName, hdu, metadata, bbox, origin);

- ``fileName`` is the name of the file to read.
- ``hdu`` is the index of the FITS Header Data Unit (HDU) to read.
  The default, ``fits::DEFAULT_HDU``, reads the first HDU, or the next one if the first HDU is empty.
- ``metadata``, if it's given, is filled with the contents of the FITS header.
- If the bounding box ``bbox`` is given, only that part of the image is read (and the image's origin, ``xy0``, is set accordingly).
  ``origin`` specifies whether ``bbox`` is in the ``PARENT`` or ``LOCAL`` coordinate system of the image in the file (see :ref:`lsst.afw.image-indexing-conventions`).

Images are written to FITS files with their ``writeFits`` methods.
If the ``mode`` argument of ``writeFits`` is ``"a"``, the data is appended to the file as new HDUs, rather than replacing the file.

A :cpp:class:`MaskedImage` is written as a multi-extension FITS file, with three HDUs (after an empty primary HDU) for the image, the mask, and the variance.
The HDUs are identified by their ``EXTTYPE`` header keyword, whose value is ``IMAGE``, ``MASK``, or ``VARIANCE``.
When a :cpp:class:`MaskedImage` is read, the ``EXTTYPE`` keyword must have the expected value, if it's present.
Reading a :cpp:class:`MaskedImage` from a FITS file that doesn't have ``MASK`` or ``VARIANCE`` HDUs succeeds, unless the ``needAllHdus`` argument is ``true``: the missing planes are set to 0.

An :cpp:class:`Exposure` also writes its other components, such as its WCS and PSF, to the file; see :ref:`lsst.afw.image-exposure-fits-metadata` for the components that are stored as FITS header keywords.
