.. cpp:namespace:: lsst::afw::table::io

.. _lsst.afw.table-persistence:

#######################
Table-based persistence
#######################

.. _lsst.afw.table-persistence-overview:

Overview
========

The classes in the :ref:`lsst::afw::table::io <cpp-api-lsst-afw-table-io>` namespace provide an interface for persisting arbitrary objects to ``afw::table`` catalogs, and through that interface, a way to save them to FITS binary tables.
The interface consists of four main classes:

:cpp:class:`Persistable`
   A base class for all objects that can be persisted to tables.
   It contains virtual member functions for writing the object to an :cpp:class:`OutputArchive`, and concrete member functions that write individual objects directly to FITS files.

:cpp:class:`PersistableFactory`
   A base class for factory objects that can reconstruct persistables.
   These are held in a singleton registry and associated with a particular string, so this string can be saved and used to locate the correct factory when an object is loaded.

:cpp:class:`OutputArchive`
   A concrete class that represents a collection of persistables that have been converted to table form.
   It maps persistable pointers to unique integer IDs, making it possible to persist multiple ``shared_ptr``\ s without duplication.

:cpp:class:`InputArchive`
   A concrete class that represents a collection of persistables that have been loaded from their table form.
   It maps unique IDs to persistable pointers, allowing ``shared_ptr`` relationships to be reconstructed correctly.

There are also a few smaller "helper" classes:

:cpp:class:`PersistableFacade`
   A `CRTP <https://en.wikipedia.org/wiki/Curiously_recurring_template_pattern>`_ base class for persistables that adds static member functions for reading from FITS and returning a derived type.

:cpp:class:`OutputArchiveHandle`
   A lightweight proxy class used by ``Persistable::write`` to save itself to an :cpp:class:`OutputArchive`.

:cpp:struct:`ArchiveIndexSchema`
   A singleton class that holds the schema and keys of the index catalog that describes an archive.
   It also serves as a useful example of how to handle key and schema objects for persistable subclasses whose size is fixed.

:cpp:class:`CatalogVector`
   A trivial subclass of ``std::vector<BaseCatalog>`` that's really just a forward-declarable typedef.

.. _lsst.afw.table-persistence-howto:

Implementing a Persistable subclass
===================================

:cpp:class:`Persistable` itself doesn't have any pure virtual member functions (instead, it has default implementations that throw exceptions), so it's generally safe to make an existing class inherit from :cpp:class:`Persistable` even if you don't implement persistence.
If you do want to implement table-based persistence, there are a few steps to follow:

- The base class of the class hierarchy should inherit from :cpp:class:`Persistable`.

- All classes should inherit from ``PersistableFacade<T>``, and this should be the *first* in the list of base classes (or at least ahead of :cpp:class:`Persistable` or any other class that inherits from it).
  It isn't necessary to do this at every level, but it can save users from having to do dynamic casts themselves, for example:

  .. code-block:: cpp

     std::shared_ptr<Derived> obj = Derived::readFits(...);

  rather than:

  .. code-block:: cpp

     std::shared_ptr<Derived> obj = std::dynamic_pointer_cast<Derived>(Base::readFits(...));

- All concrete classes should reimplement ``Persistable::isPersistable``, ``Persistable::write``, and ``Persistable::getPersistenceName``.

- All concrete classes should have a corresponding subclass of :cpp:class:`PersistableFactory`, and should have exactly one instance of this factory subclass in a static-scope variable.
  Usually both of these are within an anonymous namespace in a source file.

Here's a complete example for an abstract base class ``Base`` and a derived class ``Derived``, starting with the header file:

.. code-block:: cpp

   #include "lsst/afw/table/io/Persistable.h"

   using namespace lsst::afw::table::io;  // just for brevity; not actually recommended

   class Base : public PersistableFacade<Base>, public Persistable {
       // no new code needed here, unless the base class is also concrete
   };

   class Derived : public PersistableFacade<Derived>, public Base {
   public:
       // some data members, just to give us interesting stuff to save
       double var1;
       std::vector<std::pair<int, float>> var2;
       std::shared_ptr<Persistable> var3;

       bool isPersistable() const noexcept override { return true; }

   protected:
       std::string getPersistenceName() const override { return "Derived"; }
       void write(OutputArchiveHandle & handle) const override;
   };

This class is saved in two catalogs: one contains ``var1`` and an archive ID that refers to ``var3``, and always has exactly one record.
The second contains ``var2``, with as many records as there are elements in the vector.

Here's the source file:

.. code-block:: cpp

   #include "BaseAndDerived.h"  // the example header above
   // Some additional includes: together, these pull in almost all of afw::table, so we don't
   // want to include them in the header.
   #include "lsst/afw/table/io/OutputArchive.h"
   #include "lsst/afw/table/io/InputArchive.h"
   #include "lsst/afw/table/io/CatalogVector.h"

   using namespace lsst::afw::table;

   namespace {

   // Singleton class to hold the schema and keys, since those are fixed at compile time in this case
   struct DerivedSchema {
       Schema schema1;
       Schema schema2;
       Key<double> var1;
       Key<int> var3;
       Key<int> var2first;
       Key<float> var2second;

       static DerivedSchema const & get() {
           static DerivedSchema const instance;
           return instance;
       }

       DerivedSchema(DerivedSchema const &) = delete;
       DerivedSchema & operator=(DerivedSchema const &) = delete;

   private:
       DerivedSchema() : schema1(), schema2(),
           var1(schema1.addField<double>("var1", "var1")),
           var3(schema1.addField<int>("var3", "archive ID for var3")),
           var2first(schema2.addField<int>("var2first", "var2[...].first")),
           var2second(schema2.addField<float>("var2second", "var2[...].second"))
       {}
   };

   class DerivedFactory : public PersistableFactory {
   public:
       std::shared_ptr<Persistable> read(InputArchive const & archive,
                                         CatalogVector const & catalogs) const override {
           DerivedSchema const & keys = DerivedSchema::get();
           assert(catalogs.size() == 2u);
           BaseCatalog const & cat1 = catalogs.front();
           assert(cat1.getSchema() == keys.schema1);
           BaseCatalog const & cat2 = catalogs.back();
           assert(cat2.getSchema() == keys.schema2);
           auto result = std::make_shared<Derived>();
           result->var1 = cat1.front().get(keys.var1);
           int var3id = cat1.front().get(keys.var3);
           result->var3 = archive.get(var3id);
           for (auto const & record : cat2) {
               result->var2.emplace_back(record.get(keys.var2first), record.get(keys.var2second));
           }
           return result;
       }

       explicit DerivedFactory(std::string const & name) : PersistableFactory(name) {}
   };

   DerivedFactory registration("Derived");

   }  // namespace

   void Derived::write(OutputArchiveHandle & handle) const {
       DerivedSchema const & keys = DerivedSchema::get();
       int var3id = handle.put(var3);  // save the nested object and get an ID we can save instead
       BaseCatalog catalog1 = handle.makeCatalog(keys.schema1);
       BaseCatalog catalog2 = handle.makeCatalog(keys.schema2);
       std::shared_ptr<BaseRecord> record1 = catalog1.addNew();
       record1->set(keys.var1, var1);
       record1->set(keys.var3, var3id);
       for (auto const & item : var2) {
           std::shared_ptr<BaseRecord> record2 = catalog2.addNew();
           record2->set(keys.var2first, item.first);
           record2->set(keys.var2second, item.second);
       }
       handle.saveCatalog(catalog1);
       handle.saveCatalog(catalog2);
   }

.. _lsst.afw.table-persistence-format:

Archive catalog format
======================

Archives contain a sequence of :cpp:type:`~lsst::afw::table::BaseCatalog` objects, which map simply to FITS binary tables on disk.
While these catalogs contain additional metadata, which is also written to FITS headers, the only header entry actually needed to read an archive is the ``AR_NCAT`` keyword, which gives the total number of catalogs in the archive.
Other keywords are merely checked for consistency.

The first catalog is an index into the others, with a schema described more completely by the :cpp:struct:`ArchiveIndexSchema` class.
The schemas of subsequent catalogs are defined by the actual persisted objects.
Multiple objects can be present in the same catalog (in blocks of rows) if they share the same schema (usually, but not always, because they have the same type).

Because the schemas are fully documented in the headers, the archive catalog format is largely self-describing.
This means that it can be inefficient for archives that contain a small number of distinct objects rather than a large number of similar objects, especially because the FITS standard specifies a minimum size for FITS headers, resulting in a lot of wasted space.
