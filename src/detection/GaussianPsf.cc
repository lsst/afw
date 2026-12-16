// -*- LSST-C++ -*-
/*
 * LSST Data Management System
 * Copyright 2008-2014 LSST Corporation.
 *
 * This product includes software developed by the
 * LSST Project (http://www.lsst.org/).
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the LSST License Statement and
 * the GNU General Public License along with this program.  If not,
 * see <http://www.lsstcorp.org/LegalNotices/>.
 */

#include <memory>
#include <boost/format.hpp>

#include "ndarray/eigen.h"

#include "lsst/afw/detection/GaussianPsf.h"
#include "lsst/afw/table/io/OutputArchive.h"
#include "lsst/afw/table/io/CatalogVector.h"
#include "lsst/afw/table/aggregates.h"
#include "lsst/afw/table/io/Persistable.cc"

namespace lsst {
namespace afw {

template std::shared_ptr<detection::GaussianPsf> table::io::PersistableFacade<
        detection::GaussianPsf>::dynamicCast(std::shared_ptr<table::io::Persistable> const&);

namespace detection {

namespace {

// Read-only singleton struct containing the schema and keys that a GaussianPsf is mapped
// to in record persistence.
struct GaussianPsfPersistenceHelper {
    afw::table::Schema schema;
    afw::table::PointKey<int> dimensions;
    afw::table::Key<double> sigma;

    static GaussianPsfPersistenceHelper const& get() {
        static GaussianPsfPersistenceHelper instance;
        return instance;
    }

    // No copying
    GaussianPsfPersistenceHelper(const GaussianPsfPersistenceHelper&) = delete;
    GaussianPsfPersistenceHelper& operator=(const GaussianPsfPersistenceHelper&) = delete;

    // No moving
    GaussianPsfPersistenceHelper(GaussianPsfPersistenceHelper&&) = delete;
    GaussianPsfPersistenceHelper& operator=(GaussianPsfPersistenceHelper&&) = delete;

private:
    GaussianPsfPersistenceHelper()
            : schema(),
              dimensions(afw::table::PointKey<int>::addFields(schema, "dimensions",
                                                              "width/height of realization of Psf", "pixel")),
              sigma(schema.addField<double>("sigma", "radius of Gaussian", "pixel")) {}
};

class GaussianPsfFactory : public afw::table::io::PersistableFactory {
public:
    std::shared_ptr<afw::table::io::Persistable> read(InputArchive const& archive,
                                                      CatalogVector const& catalogs) const override {
        static GaussianPsfPersistenceHelper const& keys = GaussianPsfPersistenceHelper::get();
        LSST_ARCHIVE_ASSERT(catalogs.size() == 1u);
        LSST_ARCHIVE_ASSERT(catalogs.front().size() == 1u);
        afw::table::BaseRecord const& record = catalogs.front().front();
        LSST_ARCHIVE_ASSERT(record.getSchema() == keys.schema);
        return std::make_shared<GaussianPsf>(record.get(keys.dimensions.getX()),
                                             record.get(keys.dimensions.getY()), record.get(keys.sigma));
    }

    GaussianPsfFactory(std::string const& name) : afw::table::io::PersistableFactory(name) {}
};

GaussianPsfFactory registration("GaussianPsf");

void checkDimensions(lsst::geom::Extent2I const& dimensions) {
    if (dimensions.getX() < 1 || dimensions.getY() < 1 || dimensions.getX() % 2 == 0 ||
        dimensions.getY() % 2 == 0) {
        throw LSST_EXCEPT(pex::exceptions::InvalidParameterError,
                          str(boost::format("GaussianPsf dimensions must be positive and odd; got %1% x %2%") %
                              dimensions.getX() % dimensions.getY()));
    }
}

}  // namespace

GaussianPsf::GaussianPsf(int width, int height, double sigma)
        : Psf(true), _dimensions(width, height), _sigma(sigma) {
    checkDimensions(_dimensions);
}

GaussianPsf::GaussianPsf(lsst::geom::Extent2I const& dimensions, double sigma)
        : Psf(true), _dimensions(dimensions), _sigma(sigma) {
    checkDimensions(_dimensions);
}

GaussianPsf::GaussianPsf(GaussianPsf const&) = default;
GaussianPsf::GaussianPsf(GaussianPsf&&) = default;
GaussianPsf::~GaussianPsf() = default;

std::shared_ptr<afw::detection::Psf> GaussianPsf::clone() const {
    return std::make_shared<GaussianPsf>(_dimensions, _sigma);
}

std::shared_ptr<afw::detection::Psf> GaussianPsf::resized(int width, int height) const {
    return std::make_shared<GaussianPsf>(lsst::geom::Extent2I(width, height), _sigma);
}

std::string GaussianPsf::getPersistenceName() const { return "GaussianPsf"; }

std::string GaussianPsf::getPythonModule() const { return "lsst.afw.detection"; }

void GaussianPsf::write(OutputArchiveHandle& handle) const {
    static GaussianPsfPersistenceHelper const& keys = GaussianPsfPersistenceHelper::get();
    afw::table::BaseCatalog catalog = handle.makeCatalog(keys.schema);
    std::shared_ptr<afw::table::BaseRecord> record = catalog.addNew();
    (*record)[keys.dimensions.getX()] = _dimensions.getX();
    (*record)[keys.dimensions.getY()] = _dimensions.getY();
    (*record)[keys.sigma] = getSigma();
    handle.saveCatalog(catalog);
}

std::shared_ptr<GaussianPsf::Image> GaussianPsf::doComputeKernelImage(lsst::geom::Point2D const&,
                                                                      image::Color const&) const {
    std::shared_ptr<Image> r(new Image(computeBBox(getAveragePosition())));
    Image::Array array = r->getArray();
    double sum = 0.0;
    for (int yIndex = 0, y = r->getY0(); yIndex < _dimensions.getY(); ++yIndex, ++y) {
        Image::Array::Reference row = array[yIndex];
        for (int xIndex = 0, x = r->getX0(); xIndex < _dimensions.getX(); ++xIndex, ++x) {
            sum += row[xIndex] = std::exp(-0.5 * (x * x + y * y) / (_sigma * _sigma));
        }
    }
    ndarray::asEigenMatrix(array) /= sum;
    return r;
}

double GaussianPsf::doComputeApertureFlux(double radius, lsst::geom::Point2D const& position,
                                          image::Color const& color) const {
    return 1.0 - std::exp(-0.5 * radius * radius / (_sigma * _sigma));
}

geom::ellipses::Quadrupole GaussianPsf::doComputeShape(lsst::geom::Point2D const& position,
                                                       image::Color const& color) const {
    return geom::ellipses::Quadrupole(_sigma * _sigma, _sigma * _sigma, 0.0);
}

lsst::geom::Box2I GaussianPsf::doComputeBBox(lsst::geom::Point2D const& position,
                                             image::Color const& color) const {
    return lsst::geom::Box2I(lsst::geom::Point2I(-_dimensions / 2),
                             _dimensions);  // integer truncation intentional
}
}  // namespace detection
}  // namespace afw
}  // namespace lsst
