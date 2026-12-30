#
# LSST Data Management System
# Copyright 2017 LSST Corporation.
#
# This product includes software developed by the
# LSST Project (http://www.lsst.org/).
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the LSST License Statement and
# the GNU General Public License along with this program.  If not,
# see <http://www.lsstcorp.org/LegalNotices/>.
#

import contextlib
import os
import resource
import unittest

import numpy as np

from lsst.daf.base import PropertyList

import lsst.afw.detection
import lsst.afw.fits
import lsst.afw.image
import lsst.afw.math
import lsst.afw.table
import lsst.geom
import lsst.utils.tests

testPath = os.path.abspath(os.path.dirname(__file__))


class FitsTestCase(lsst.utils.tests.TestCase):

    def setUp(self):
        # May appear only once in the FITS file (because cfitsio will insist on putting them there)
        self.single = ["SIMPLE", "BITPIX", "EXTEND", "NAXIS"]

    def writeAndRead(self, header):
        """Write the supplied header and read it back again.
        """
        fitsFile = lsst.afw.fits.MemFileManager()
        with lsst.afw.fits.Fits(fitsFile, "w") as fits:
            fits.createEmpty()
            fits.writeMetadata(header)
        with lsst.afw.fits.Fits(fitsFile, "r") as fits:
            metadata = fits.readMetadata()
        return metadata

    def testSimpleIO(self):
        """Check that a simple header can be written and read back."""

        expected = {
            "ASTRING": "Test String",
            "ANUNDEF": None,
            "AFLOAT": 3.1415,
            "ANINT": 42,
        }

        header = PropertyList()
        for k, v in expected.items():
            header[k] = v

        output = self.writeAndRead(header)

        # Remove keys added by cfitsio
        for k in self.single:
            if k in output:
                del output[k]
        if "COMMENT" in output:
            del output["COMMENT"]

        self.assertEqual(output.toDict(), header.toDict())

    def testReadEmptyValue(self):
        """Read a header with an extended comment including an empty value."""
        testFile = os.path.join(testPath, "data", "ticket42210.fits")
        metadata = lsst.afw.fits.readMetadata(testFile)
        self.assertEqual(
            metadata.getComment("TTYPE251"),
            "ellipse used to set the pixel region for the final fit (before "
            "applying bad pixel mask)"
        )

    def testReadUndefined(self):
        """Read a header with some undefined values that might override."""
        testFile = os.path.join(testPath, "data", "ticket18864.fits")
        metadata = lsst.afw.fits.readMetadata(testFile)

        # Neither of these should be arrays despite having doubled keywords
        # The first value for ADC-STR should override the second undef value
        self.assertAlmostEqual(metadata.getScalar("ADC-STR"), 22.01)

        # The value for DOM-WND should be the second value since the first
        # was undefined
        self.assertAlmostEqual(metadata.getScalar("DOM-WND"), 4.8)

    def testReadBlankKeywordComment(self):
        """Read a header that uses blank keyword comments."""
        testFile = os.path.join(testPath, "data", "ticket20143.fits")
        metadata = lsst.afw.fits.readMetadata(testFile)

        self.assertEqual("---- Checksums ----", metadata["COMMENT"])
        self.assertNotIn("", metadata, "Check empty strings as keys")

    def testIgnoreKeywords(self):
        """Check that certain keywords are ignored in read/write of headers"""
        # May not appear at all in the FITS file (cfitsio doesn't write these by default)
        notAtAll = [
            # FITS core keywords
            "GCOUNT", "PCOUNT", "XTENSION", "BSCALE", "BZERO", "TZERO", "TSCAL",
            # FITS compression keywords
            "ZBITPIX", "ZIMAGE", "ZCMPTYPE", "ZSIMPLE", "ZEXTEND", "ZBLANK", "ZDATASUM", "ZHECKSUM",
            "ZNAXIS", "ZTILE", "ZNAME", "ZVAL", "ZQUANTIZ",
            # Not essential these be excluded, but will prevent fitsverify warnings
            "DATASUM", "CHECKSUM",
        ]
        # Additional keywords to check; these should go straight through
        # Some of these are longer/shorter versions of strings above,
        # to test that the checks for just the start of strings is working.
        others = ["FOOBAR", "SIMPLETN", "DATASUMX", "NAX", "SIM"]

        header = PropertyList()
        for ii, key in enumerate(self.single + notAtAll + others):
            header.add(key, ii)
        metadata = self.writeAndRead(header)
        for key in self.single:
            self.assertEqual(metadata.valueCount(key), 1, key)
        for key in notAtAll:
            self.assertEqual(metadata.valueCount(key), 0, key)
        for key in others:
            self.assertEqual(metadata.valueCount(key), 1, key)

    def testUndefinedVector(self):
        header = PropertyList()
        header.set("FOO", [None, None])
        metadata = self.writeAndRead(header)
        self.assertEqual(metadata.getArray("FOO"), [None, None])

    def test_ticket_dm_36207(self):
        # test whether moving to invalid HDU and then moving back throws or not
        testfile = os.path.join(testPath, "data", "parent.fits")
        fts = lsst.afw.fits.Fits(testfile, "r")

        # parent.fits has 2 HDUs.
        with self.assertRaises(lsst.afw.fits.FitsError):
            fts.setHdu(5)

        # check that we can move back to primary HDU and pull out a header
        fts.setHdu(0)
        mdattest = fts.readMetadata()["COMMENT"]
        self.assertIn("and Astrophysics', volume 376, page 359;", mdattest)

    def testNamedHeaderNavigate(self):
        testfile = os.path.join(testPath, "data", "multi_extension_metadata.fits")

        # load metadata from the extra table header
        md_extra_tab = lsst.afw.fits.readMetadata(testfile, hduName="EXTRA_TAB")
        # assert the value we put in is in the read metadata
        self.assertTrue("FVALUE" in md_extra_tab)

        # load metadata from the extra image header, do same test
        md_extra_im = lsst.afw.fits.readMetadata(testfile, hduName="EXTRA_IM")
        self.assertTrue("BLORP" in md_extra_im)

        # now try to load a non-existent named HDU and check that we throw
        with self.assertRaises(lsst.afw.fits.FitsError):
            lsst.afw.fits.readMetadata(testfile, hduName="CORDON_BLEAU")

    def testReallyLongString(self):
        """Check that long keywords have long strings parsed correctly"""
        header = PropertyList()
        key = "LSST FOO BAR KEYWORD"
        longString = (
            "Some very very very really really really REALLY super-duper long string value so we blast past "
            "the end of not only the 80 char limit but also the two times 80 char limit and then some more."
        )

        for keyword in (key, "HIERARCH " + key):
            header[keyword] = longString
            manager = lsst.afw.fits.MemFileManager()
            fits = lsst.afw.fits.Fits(manager, "w")
            fits.createEmpty()
            fits.writeMetadata(header)
            fits.closeFile()
            new = lsst.afw.fits.Fits(manager, "r").readMetadata(True)
            self.assertEqual(new[key], longString)

    def testApostrophes(self):
        """Check that strings with apostrophes are read back unchanged, also
        if they continue on other cards.
        """
        header = PropertyList()
        header["SHORT"] = "Barnard's star"
        header["ATSTART"] = "'quoted' text"
        header["ONLY"] = "'"
        header["TWO"] = "two '' together"
        header["ATEND"] = "the stars'"
        header["SLASH"] = "a 'b' / 'c'"
        # Apostrophes at each position relative to the ends of the cards.
        for i in range(70):
            header[f"LONG{i}"] = "x"*i + " 'parent' and 'peakId' / it's unique " + "y"*100 + "'s end"
        expected = header.toDict()
        # A second cycle would double any apostrophe that is still escaped.
        for cycle in range(2):
            header = self.writeAndRead(header)
            self.assertEqual({key: header[key] for key in expected}, expected)
            self.assertNotIn("CONTINUE", header)

    def testCommentAfterApostrophes(self):
        """Check that comments are read after strings with apostrophes."""
        header = PropertyList()
        header.set("LONG", "x"*60 + " it's / a long string", "The comment's text")
        header.set("SHORT", "it's / short", "Another comment")
        output = self.writeAndRead(header)
        self.assertEqual(output.getComment("SHORT"), "Another comment")
        self.assertEqual(output["LONG"], header["LONG"])
        self.assertIn("comment's text", output.getComment("LONG"))


@contextlib.contextmanager
def limitedFileSize(size):
    """Let writes beyond the given size of a file fail, as on a full disk.

    Parameters
    ----------
    size : `int`
        The largest size of a file, in bytes.
    """
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (size, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))


class FullDiskTestCase(lsst.utils.tests.TestCase):
    """Test that a file that cannot be written completely raises an exception.

    cfitsio holds back the last blocks of a file until it is closed, so the
    error appears only then.
    """

    def assertRaisesIfCut(self, write):
        """Check that writing raises if the last FITS block does not fit.

        Parameters
        ----------
        write : `~collections.abc.Callable`
            Function that writes a file, given its name.
        """
        with lsst.utils.tests.getTempFilePath(".fits") as filename:
            write(filename)
            size = os.path.getsize(filename)
            os.unlink(filename)
            with limitedFileSize(size - 2880):
                with self.assertRaises(lsst.afw.fits.FitsError):
                    write(filename)

    def testImages(self):
        exposure = lsst.afw.image.ExposureF(100, 100)
        exposure.image.array[:] = np.random.default_rng(1).normal(size=(100, 100))
        for name, obj in (("image", exposure.image), ("mask", exposure.mask),
                          ("masked image", exposure.maskedImage), ("exposure", exposure)):
            with self.subTest(name=name):
                self.assertRaisesIfCut(obj.writeFits)

    def testCompressedImages(self):
        exposure = lsst.afw.image.ExposureF(100, 100)
        exposure.image.array[:] = np.random.default_rng(1).normal(size=(100, 100))
        options = lsst.afw.fits.CompressionOptions()
        for name, obj, args in (("image", exposure.image, (options,)),
                                ("mask", exposure.mask, (options,)),
                                ("masked image", exposure.maskedImage, (options, options, options)),
                                ("exposure", exposure, (options, options, options))):
            with self.subTest(name=name):
                self.assertRaisesIfCut(lambda filename: obj.writeFits(filename, *args))

    def testCatalog(self):
        catalog = lsst.afw.table.ExposureCatalog(lsst.afw.table.ExposureTable.makeMinimalSchema())
        for i in range(10):
            catalog.addNew().setPsf(lsst.afw.detection.GaussianPsf(21, 21, 2 + 0.01*i))
        self.assertRaisesIfCut(catalog.writeFits)

    def testPersistable(self):
        self.assertRaisesIfCut(lsst.afw.image.PhotoCalib(1.5, 0.1).writeFits)

    def testBackgroundList(self):
        box = lsst.geom.Box2I(lsst.geom.Point2I(0, 0), lsst.geom.Extent2I(100, 100))
        background = lsst.afw.math.BackgroundMI(box, lsst.afw.image.MaskedImageF(5, 5))
        backgrounds = lsst.afw.math.BackgroundList((
            background, lsst.afw.math.Interpolate.LINEAR, lsst.afw.math.REDUCE_INTERP_ORDER,
            lsst.afw.math.ApproximateControl.UNKNOWN, 0, 0, False))
        self.assertRaisesIfCut(backgrounds.writeFits)

    def testExceptionInContext(self):
        """An error on closing must not replace an earlier exception."""
        with lsst.utils.tests.getTempFilePath(".fits") as filename:
            with limitedFileSize(0):
                with self.assertRaisesRegex(ValueError, "earlier"):
                    with lsst.afw.fits.Fits(filename, "w") as fits:
                        fits.createEmpty()
                        raise ValueError("earlier")

    def testCloseTwice(self):
        with lsst.utils.tests.getTempFilePath(".fits") as filename:
            with lsst.afw.fits.Fits(filename, "w") as fits:
                fits.createEmpty()
                fits.closeFile()


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    import sys
    setup_module(sys.modules[__name__])
    unittest.main()
