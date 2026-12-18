.. py:currentmodule:: lsst.afw.image

.. _lsst.afw.image-mask-planes:

####################
How mask planes work
####################

There is no universally-adopted standard for how the bits in a mask are interpreted, so the LSST code tries to be flexible.
The mapping from names to bits is defined by a dictionary in the `Mask` class (for example, ``EDGE`` is bit 4, which corresponds to the bit mask ``2**4 == 0x10``).

When a `Mask` is created, the dictionary is initialized with a number of useful values.
A convenience method is provided to list them:

>>> import lsst.afw.image as afwImage
>>> Mask = afwImage.Mask
>>> msk = Mask()
>>> msk.printMaskPlanes()
Plane 0 -> BAD
Plane 3 -> CR
Plane 5 -> DETECTED
Plane 6 -> DETECTED_NEGATIVE
Plane 4 -> EDGE
Plane 2 -> INTRP
Plane 8 -> NO_DATA
Plane 1 -> SAT
Plane 10 -> STREAK
Plane 7 -> SUSPECT
Plane 9 -> VIGNETTED

The examples below use this function to show masks in name order:

>>> def showMask(msk, msg="???"):
...     print("%-15s" % msg, " ".join(sorted([str(x) for x in msk.getMaskPlaneDict().items()])))

You can add more mask planes:

>>> rhl = msk.addMaskPlane("RHL")
>>> showMask(msk, "msk")
msk             ('BAD', 0) ('CR', 3) ('DETECTED', 5) ('DETECTED_NEGATIVE', 6) ('EDGE', 4) ('INTRP', 2) ('NO_DATA', 8) ('RHL', 11) ('SAT', 1) ('STREAK', 10) ('SUSPECT', 7) ('VIGNETTED', 9)
>>> msk |= Mask.getPlaneBitMask("RHL")  # set the RHL bits

That last example was a little misleading: ``Mask.addMaskPlane("RHL")`` would have worked just as well, as `Mask.addMaskPlane` is a static method: it adds the named mask plane to all masks.
A mask plane can be removed just as easily, with `Mask.removeMaskPlane`:

>>> Mask.removeMaskPlane("RHL")
>>> showMask(Mask(), "default Mask")
default Mask    ('BAD', 0) ('CR', 3) ('DETECTED', 5) ('DETECTED_NEGATIVE', 6) ('EDGE', 4) ('INTRP', 2) ('NO_DATA', 8) ('SAT', 1) ('STREAK', 10) ('SUSPECT', 7) ('VIGNETTED', 9)

Note that `Mask.getMaskPlaneDict` is *not* static: an object had to be created to call it.

Unfortunately, there's a problem: the ``RHL`` bit was set in ``msk``, but now it's gone.
The resolution is that each mask remembers the version of the mask dictionary that was current when it was created, so:

>>> showMask(msk, "msk")
msk             ('BAD', 0) ('CR', 3) ('DETECTED', 5) ('DETECTED_NEGATIVE', 6) ('EDGE', 4) ('INTRP', 2) ('NO_DATA', 8) ('RHL', 11) ('SAT', 1) ('STREAK', 10) ('SUSPECT', 7) ('VIGNETTED', 9)

To get rid of the ``RHL`` bit of ``msk``, use ``msk.removeAndClearMaskPlane("RHL")``, or ``msk.removeAndClearMaskPlane("RHL", True)`` to also remove ``RHL`` from the default mask dictionary.
This does two things: it clears any ``RHL`` bits that are set in the mask (`Mask.removeAndClearMaskPlane` isn't static, so it can do that), and it removes ``RHL`` from the mask's dictionary.

You can make things inconsistent if you try:

>>> Mask.clearMaskPlaneDict()
>>> p0 = Mask.addMaskPlane("P0")
>>> p1 = Mask.addMaskPlane("P1")
>>> print("Planes:", p0, p1, Mask.addMaskPlane("P1"))  # re-adding a plane has no effect
Planes: 0 1 1
>>> msk = Mask()
>>> Mask.removeMaskPlane("P0")
>>> Mask.removeMaskPlane("P1")
>>> showMask(Mask(), "default Mask")
default Mask
>>> showMask(msk, "msk")
msk             ('P0', 0) ('P1', 1)
>>> p1 = Mask.addMaskPlane("P1")
>>> p0 = Mask.addMaskPlane("P0")
>>> msk2 = Mask()
>>> showMask(msk2, "msk2")
msk2            ('P0', 1) ('P1', 0)

But you can't actually do much harm:

>>> msk |= msk2
Traceback (most recent call last):
  File "<stdin>", line 1, in <module>
lsst.pex.exceptions.wrappers.RuntimeError:
  File "src/image/Mask.cc", line 497, in void lsst::afw::image::Mask<>::checkMaskDictionaries(const Mask<MaskPixelT> &) [MaskPixelT = int]
    Mask dictionaries do not match {0}
lsst::pex::exceptions::RuntimeError: 'Mask dictionaries do not match'

Rather than comparing the versions of the dictionaries, their contents are compared, so:

>>> showMask(msk, "msk")
msk             ('P0', 0) ('P1', 1)
>>> msk.removeAndClearMaskPlane("P0")
>>> msk.removeAndClearMaskPlane("P1")
>>> p0 = Mask.addMaskPlane("P0")
>>> p1 = Mask.addMaskPlane("P1")
>>> showMask(msk, "msk")
msk             ('P0', 1) ('P1', 0)
>>> msk |= msk2

The errant planes were removed from ``msk``, and then the planes that are already defined in the default dictionary were added again.

Adding planes has no such difficulties, so planes are added to all pre-existing dictionaries that don't have conflicts:

>>> msk = Mask()
>>> Mask.addMaskPlane("P2")
2
>>> showMask(msk, "msk")
msk             ('P0', 1) ('P1', 0) ('P2', 2)

However, as expected, this raises an exception:

>>> msk2 = Mask()
>>> msk.removeAndClearMaskPlane("P2")
>>> msk |= msk2
Traceback (most recent call last):
  ...
lsst.pex.exceptions.wrappers.RuntimeError: ...

What does "conflicts" mean?
Here's an example:

>>> Mask.removeMaskPlane("P0")
>>> Mask.addMaskPlane("P3")
1
>>> Mask.addMaskPlane("P0")
3
>>> showMask(msk, "msk")
msk             ('P0', 1) ('P1', 0)
>>> showMask(Mask(), "default Mask")
default Mask    ('P0', 3) ('P1', 0) ('P2', 2) ('P3', 1)

``msk`` hasn't acquired a ``P3`` plane, because its plane 1 is already in use.
