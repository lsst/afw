.. py:currentmodule:: lsst.afw.display

.. _lsst.afw.display-using:

#####################
How to display images
#####################

The image display code in ``lsst.afw.display`` is backend-agnostic: backends, such as ds9 (provided by `display_ds9 <https://github.com/lsst/display_ds9>`_), Firefly (provided by `display_firefly <https://github.com/lsst/display_firefly>`_), and matplotlib (provided by `display_matplotlib <https://github.com/lsst/display_matplotlib>`_), are implemented in other packages.
The interface is object oriented: opening a display returns an object.

The workhorse method is `Display.mtv`.
The simplest use is to set up afw and a display backend package, such as display_ds9, start ds9 (you may have to install it yourself) and Python, and type:

.. code-block:: python

   import lsst.afw.display as afwDisplay
   import lsst.afw.image as afwImage

   im = afwImage.ImageF("myFile.fits")

   disp = afwDisplay.getDisplay()
   disp.mtv(im)

Rather than saving ``disp`` in a variable, you can write:

.. code-block:: python

   afwDisplay.getDisplay().mtv(im)

and if the display doesn't exist, it's created for you.
You can write, for example:

.. code-block:: python

   disp = afwDisplay.getDisplay(2, "virtualDevice")

to create a rather useless display, named "2", using the do-nothing ``virtualDevice`` backend; you're more likely to specify a backend like ``"ds9"`` or ``"firefly"``.

You can display images in multiple frames, either by explicitly specifying the frame, or by setting the default with `setDefaultFrame`.
ds9 uses integers as its frame identifiers, but other display backends may use other types (for example, strings).

See `Display` for all the supported commands.

Whenever you're drawing more than a few glyphs, we *strongly* recommend that you turn on buffering (it's certainly necessary with the ds9 backend).
The simplest way to do this is with Python's ``with`` statement:

.. code-block:: python

   with disp.Buffering():
       for source in sourceList:
           disp.dot("o", source.getX(), source.getY())

You can explicitly flush the buffer at any time with `Display.flush`.

.. _lsst.afw.display-image-types:

How lsst.afw.display handles different image types
==================================================

`Display.mtv` handles all of the LSST image types:

``Image``
   The pixels are displayed on your image display.
   Images don't have a WCS, so no astronomical WCS information is available, but the ``WCSA`` and ``WCSB`` coordinate systems are supported: the former is 0-indexed pixel coordinates allowing for the image's ``xy0``, and the latter is 0-indexed pixel coordinates relative to the bottom-left pixel being ``(0, 0)``.

   `Display.mtv` accepts an optional ``wcs`` argument, which allows you to provide an astronomical WCS (but if you have a ``DecoratedImage`` or an ``Exposure``, this is done for you).

``DecoratedImage``
   Displayed like an ``Image``, but with the default WCS set from the WCS of the ``DecoratedImage``.

``Mask``
   Overlay the current display with the mask.

   Each bit plane may be given a separate color; you can inspect the current mapping with `Display.getMaskPlaneColor`, or set it with `Display.setMaskPlaneColor`.
   If a mask plane has no defined color, one is chosen for you.

   You may vary the transparency of the mask, either with the GUI of the display, or with, for example, ``setMaskTransparency(50)``.

``MaskedImage``
   The pixels of the image plane are displayed, overlaid with the mask.
   If you want to look at the variance too, you'll need to write something like:

   .. code-block:: python

      mi = afwImage.MaskedImageF("mi.fits")
      disp.mtv(mi)

      afwDisplay.getDisplay(1).mtv(mi.getVariance())
      afwDisplay.getDisplay(1).mtv(mi.getMask())

``Exposure``
   Displayed like a ``MaskedImage``, but with the default WCS set from the WCS of the ``Exposure``.

.. _lsst.afw.display-configuration:

How to configure the display
============================

The recommended way to set your preferred display backend is with Python's startup file.
For example, if you have set the ``PYTHONSTARTUP`` environment variable to :file:`~/.pythonrc`, you'd edit :file:`~/.pythonrc` to say something like:

.. code-block:: python

   try:
       import lsst.afw.display as afwDisplay
   except ImportError:
       afwDisplay = None

   if afwDisplay:
       try:
           afwDisplay.setDefaultBackend("myDevice")  # or "ds9"
       except RuntimeError as e:
           print(e)

       afwDisplay.setDefaultMaskTransparency(75)

.. _lsst.afw.display-mosaics:

How to build a mosaic image
===========================

There are facilities to build mosaics of images in ``lsst.afw.display.utils`` (these are mosaics in the sense of a tiled floor, not astrophysical mosaics projected on the sky).

The basic class is ``Mosaic``:

.. code-block:: python

   from lsst.afw.display.utils import Mosaic

   m = Mosaic()
   m.setGutter(5)
   m.setBackground(10)
   m.setMode("square")                   # the default

   mosaic = m.makeMosaic([im1, im2, im3])  # build the mosaic
   display = afwDisplay.getDisplay()
   display.mtv(mosaic)                     # display it
   m.drawLabels(["Label 1", "Label 2", "Label 3"], display)  # label the panels

   # Another way to build a mosaic (no need to build the images and labels lists)
   images = [im1, im2, im3]
   labels = ["Label 1", "Label 2", "Label 3"]

   m = Mosaic()
   for i in range(len(images)):
       m.append(images[i], labels[i])

   mosaic = m.makeMosaic()
   display.mtv(mosaic)
   m.drawLabels(display=display)

You can get the bounding box of the ``(ix, iy)``\ th (or ``n``\ th) panel with ``Mosaic.getBBox``.
