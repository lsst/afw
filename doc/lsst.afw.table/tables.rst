.. py:currentmodule:: lsst.afw.table

.. cpp:namespace:: lsst::afw::table

.. _lsst.afw.table-tables:

#############################
Tables, records, and catalogs
#############################

.. _lsst.afw.table-basic-usage:

Basic usage
===========

In C++:

.. code-block:: cpp

   #include "lsst/afw/table.h"
   #include "ndarray/eigen.h"

   using namespace lsst::afw::table;

   Schema schema;
   Key<int> k1 = schema.addField<int>("f1", "doc for f1");
   Key<float> k2 = schema.addField<float>("f2", "doc for f2", "units for f2");
   Key<Array<double>> k3 = schema.addField<Array<double>>("f3", "doc for f3", "units for f3", 5);
   BaseCatalog catalog(schema);
   for (int i = 1; i <= 3; ++i) {
       std::shared_ptr<BaseRecord> record = catalog.addNew();
       record->set(k1, i);
       record->set(k2, i*3.14);
       ndarray::Array<double,1> a3 = (*record)[k3];  // operator[] allows in-place edits for some fields
       ndarray::asEigenArray(a3).setRandom();
       a3.deep() += i;
   }
   BaseColumnView columns = catalog.getColumnView();
   std::cout << columns[k1] << ", " << columns[k2] << ", " << columns[k3];

In Python:

.. code-block:: python

   import numpy
   from lsst.afw.table import Schema, BaseCatalog

   schema = Schema()
   k1 = schema.addField("f1", type=numpy.int32, doc="doc for f1")
   k2 = schema.addField("f2", type=numpy.float32, doc="doc for f2", units="units for f2")
   k3 = schema.addField("f3", type="ArrayD", doc="doc for f3", units="units for f3", size=5)
   catalog = BaseCatalog(schema)
   for i in (1, 2, 3):
       record = catalog.addNew()
       record.set(k1, i)
       record.set(k2, i * 3.14)
       record[k3] = numpy.random.rand(5) + i  # ndarray::Array is numpy.ndarray in Python
   # In Python, columns can be accessed directly from the catalog
   print(catalog[k1], catalog[k2], catalog[k3])

.. _lsst.afw.table-overview:

Overview
========

The primary objects users interact with in the table library are schemas, fields, keys, tables, records, catalogs, and column views.
:cpp:class:`Schema` is a concrete class that defines the columns of a table; it behaves like a heterogeneous container of :cpp:struct:`SchemaItem` objects, which are in turn composed of :cpp:struct:`Field` and :cpp:class:`Key` objects.
A :cpp:struct:`Field` contains a name, documentation, and units, while a :cpp:class:`Key` is a lightweight opaque object used to actually access elements of the table.
Using keys for access allows reads and writes to compile down to little (if any) more than a pointer offset and a dereference.
String field names can be used instead of keys in Python (though this is less efficient), but this isn't possible in C++.

Record and table classes are defined in pairs: each record class has a one-to-one correspondence with a table class.
A record, at its simplest, is just a row in a table, though both classes are polymorphic, and derived classes can add additional functionality (such as the :cpp:class:`SourceRecord` and :cpp:class:`SourceTable` classes, for instance).
A table acts as a factory for records: all record creation (even cloning) goes through a table member function.
This is because the underlying data of records is allocated in multi-record blocks by the table.
Records thus hold a ``shared_ptr`` back to their table, as well as a pointer to their memory block, and data members that are shared by multiple records (such as the schema) are accessed through the table rather than held separately in each record.
A table doesn't hold pointers to the records it's associated with, however, or provide ways to iterate over records.

Instead, there's a separate concept of a container class, which holds a single table pointer and multiple records, and is usually just a wrapper around an STL container of record ``shared_ptr``\ s.
The :cpp:class:`CatalogT` and :cpp:class:`SortedCatalogT` class templates (better known by the ``BaseCatalog``, ``SimpleCatalog``, and ``SourceCatalog`` typedefs) are the most commonly used.
Catalogs are based on a ``std::vector`` of record ``shared_ptr``\ s, but provide accessors and iterators that yield record references, so you can use ``iter->method`` instead of ``(**iter).method``.
Most catalog operations are analogous to ``std::vector`` operations, though they often support both deep and shallow copies, and :cpp:class:`SortedCatalogT` adds sorting and lookups based on unique IDs.
Catalogs have a significantly different interface in Python, where they mimic a (limited) Python list instead of a C++ vector.

:cpp:class:`BaseColumnView` objects can be created from catalogs, and provide views into the columns of the catalog as ``ndarray::Array`` objects (in C++) or `numpy.ndarray` objects (in Python).
In Python, columns can be directly accessed from a catalog (using a private column view under the hood).
Not all records are allocated in contiguous memory, however (as discussed below), and only contiguous records can be viewed as columns.
To get columns from a non-contiguous catalog, you need to make a deep copy of it, which automatically ensures that the new catalog is contiguous.
In Python, that looks like this:

.. code-block:: python

   newCat = oldCat.copy(deep=True)

.. _lsst.afw.table-memory:

Memory and copy semantics
=========================

Tables and records are noncopyable, and are always allocated in ``shared_ptr``\ s.
Both can be deep-copied, however: tables have a ``clone()`` member function, and records can be copied by calling ``copyRecord()`` on the table.
Records are also default-constructible, in the sense that a table must always be able to create a record with no additional arguments besides what the table itself can provide (:cpp:class:`SourceTable`, for instance, sets the ID of default-constructed records with an internal ``IdFactory`` object).

The memory of a table is allocated in blocks, as in most implementations of the C++ standard library's ``std::deque``.
When the capacity of the most recent block is exhausted, a new block is allocated for future records.
The pointers to records themselves aren't pointers into these blocks (record instances are allocated as usual, with ``std::make_shared``): the block memory is accessed through a ``void`` pointer in the :cpp:class:`BaseRecord` class, and derived record classes shouldn't have to deal with it at all.

One of the advantages of this approach is that most (but not all) records are close to their neighbors in memory.
More importantly, unlike ``std::vector``, the whole table is never silently reallocated.
Finally, if a sequence of records has been allocated from the same block, their columns may be accessed as strided ``ndarray`` objects (and hence NumPy arrays in Python) with a column view.

.. _lsst.afw.table-fits:

FITS I/O
========

Records can be saved to and loaded from FITS binary tables with the ``writeFits`` and ``readFits`` member functions of the library's container classes.
Not all FITS binary table column types are supported (complex numbers, for example, aren't), but the most common ones are.
As long as a FITS binary table contains only allowed column types, it should be possible to read it into an ``afw::table`` container.

The FITS I/O functionality is implemented in the :cpp:class:`io::FitsReader` and :cpp:class:`io::FitsWriter` classes.
New table and record types usually implement subclasses of these (which can delegate most of the work to the base classes) to save derived-class data members, and ensure that loaded objects have the correct type.

Each table class can also define the interpretation of a set of bit flags that control the details of how catalogs are saved and loaded.
For instance, :cpp:class:`SourceTable` uses these to determine whether to read or write footprints with each source, and if so, whether to read or write heavy footprints as regular footprints (see :cpp:enum:`SourceFitsFlags`).
All catalog FITS I/O functions accept a ``flags`` argument, even if the underlying table object ignores it.

.. _lsst.afw.table-schemas:

Schemas
=======

Schema objects are append-only: you can add new fields, but you can never remove them.
This is because the schema creates and returns keys to fields as they're added, and removing a field from the schema would invalidate not only the key of that field, but also the keys of any fields that were added after it.
Copying a schema and adding new fields to the copy allows keys created from the original to work with tables and records that use the copy; the original can be considered a subset of the copy in this case, and this can be tested with :cpp:func:`Schema::contains`.
Containment tests and the equality comparison operators of schemas only consider the position, type, and length of fields (in other words, the information contained in a key): you can rename a field in a schema without invalidating keys or changing how it's compared to other schemas.
(Note that one schema being a subset or superset of another is completely unrelated to the :cpp:class:`SubSchema` class, which is used to implement the underscore-separated namespaces discussed below.)

.. _lsst.afw.table-field-names:

Field names
===========

By convention, field names are camel case and have ``_``-separated elements.
Only letters, numbers, and underscores should be used.
These rules aren't enforced, but names that don't meet these requirements may not round-trip correctly in FITS.

Underscores should be used as a sort of namespace separator (much like ``.`` in Python; an underscore is used instead, so that field names don't need to be translated when they're used in SQL).
These namespace elements typically indicate things like the module or task containing the algorithm that produced the field, the name of the algorithm, and (finally) the name of the particular output produced by that algorithm.

For example:

- ``base_SdssShape_xx`` is produced by the ``SdssShape`` algorithm located in the meas_base package (``meas_`` is dropped, since so many algorithms are in ``meas_*`` packages; see `lsst.meas.base.generateAlgorithmName`), and this particular field represents the x-x second moment of the source.

- ``deblend_nChild`` is produced by `~lsst.meas.deblender.SourceDeblendTask`, where ``deblend`` is an abbreviation of the task, and ``nChild`` is a value produced by it.
  There are no hard rules for how to abbreviate the name of a task when generating its field names; we trust developer judgement in selecting a prefix that is both concise and unambiguous.

Note that some underscore-separated elements are themselves multiple words, such as ``SdssShape`` or ``nChild``, and CamelCase, not more underscores, is used to separate the words.
Two rules of thumb are:

- If two words aren't individually meaningful (or mean something different when separated), join them with CamelCase.

- If the prefix of a field name represents a conceptual group of multiple fields, use underscores to join the group name to the group elements.

There are also no hard rules about whether words begin with uppercase or lowercase letters, with three exceptions:

- The first namespace element (typically a module or task abbreviation) should start with a lowercase letter.

- The last namespace element (the name of a particular value) should begin with a lowercase letter.

- Names that correspond to a Python or C++ class that produces the field should start with an uppercase letter (to match the name of the class).

:cpp:class:`Schema` provides extra functionality for names with underscore-separated elements: these elements can be accessed individually with the bracket operators.
More information on this behavior can be found in the documentation of the :cpp:class:`Schema` and :cpp:class:`SubSchema` classes.

Other field strings (documentation and units) are essentially arbitrary, but shouldn't contain single quotes, as these may confuse FITS parsers (even when escaped).

.. _lsst.afw.table-variable-length-arrays:

Variable-length arrays
======================

Variable-length array fields (``Array<T>`` fields with a size of ``0``) work in a fundamentally different way from all other types: instead of using some of the contiguous memory block that other fields occupy, these fields are simply a reference-counted pointer to separately-allocated memory, and a size.
That means that it's impossible to get column views of them, and there's a bit more overhead for each one.
Whenever an array size can be known in advance, it's better to use a fixed-length array field instead.

Variable-length array fields also behave slightly differently when they're assigned to, compared to fixed-length array fields: using ``BaseRecord::set`` to assign a new array to a variable-length field replaces the old value entirely with a reference to the new array, without copying any values ("shallow assignment"), while assigning to a fixed-length array field copies the values into the memory block of the record ("deep assignment").
To copy values into a variable-length array, retrieve a reference to the array with the square bracket operator, then assign to that.
In code, if ``key`` is a ``Key`` to a variable-length array field:

.. code-block:: cpp

   record.set(key, array);   // shallow: doesn't copy values, just resets pointers; the size can change
   record[key] = array;      // deep: copies values, doesn't modify pointers; sizes must match

.. _lsst.afw.table-field-types:

Field types
===========

In C++, field types are defined by the template arguments of :cpp:class:`Key` and :cpp:struct:`Field` (among others).
Empty tag templates (``Array`` and ``Flag``) are used for compound fields.
In Python, type strings are used to set field types.
The ``Key`` and ``Field`` classes of each type can be accessed through dictionaries (for example ``Key["F"]``), but usually these type strings are only explicitly written when they're passed as the ``type`` argument of `Schema.addField`.
Some Python types can also be used in place of type strings (for example, `numpy.float32` or `lsst.geom.Angle`).

Some field types require a size argument to be passed to the ``Field`` constructor or ``Schema::addField``; while this size can be set at run time, all records must have the same size.

Not all field types support all types of data access.
All field types support atomic access to the entire field at once, with ``BaseRecord::get`` and ``BaseRecord::set``.
Some field types also support square-bracket access to references or reference-like objects (``ndarray::ArrayRef``).
Only scalar and array fields support column access with column views.

.. list-table::
   :header-rows: 1

   * - C++ type
     - Python type string
     - Python type aliases
     - C++ value (get/set) type
     - Reference access
     - Column view support
     - Dynamic size
     - Notes
   * - ``Flag``
     - ``"Flag"``
     -
     - ``bool``
     - No
     - Yes
     - No
     - Stored internally as a single bit.
   * - ``std::uint8_t``
     - ``"B"``
     - `numpy.uint8`
     - ``std::uint8_t``
     - Yes
     - Yes
     - No
     -
   * - ``std::uint16_t``
     - ``"U"``
     - `numpy.uint16`
     - ``std::uint16_t``
     - Yes
     - Yes
     - No
     -
   * - ``std::int32_t``
     - ``"I"``
     - `numpy.int32`
     - ``std::int32_t``
     - Yes
     - Yes
     - No
     -
   * - ``std::int64_t``
     - ``"L"``
     - `numpy.int64`
     - ``std::int64_t``
     - Yes
     - Yes
     - No
     -
   * - ``float``
     - ``"F"``
     - `numpy.float32`
     - ``float``
     - Yes
     - Yes
     - No
     -
   * - ``double``
     - ``"D"``
     - `float`, `numpy.float64`
     - ``double``
     - Yes
     - Yes
     - No
     -
   * - ``lsst::geom::Angle``
     - ``"Angle"``
     - `lsst.geom.Angle`
     - ``lsst::geom::Angle``
     - Yes
     - Yes
     - No
     - Column view access in Python returns an array of `numpy.float64` (in radians).
   * - ``std::string``
     - ``"String"``
     - `str`
     - ``std::string``
     - No
     - No
     - Yes
     - Strings are fixed-size; sizes must be declared when the schema is created, as with arrays.
   * - ``Array<std::uint8_t>``
     - ``"ArrayB"``
     -
     - ``ndarray::Array<std::uint8_t,1>``
     - Yes
     - Yes
     - Yes
     - ``operator[]`` returns an ``ndarray::ArrayRef``.
   * - ``Array<std::uint16_t>``
     - ``"ArrayU"``
     -
     - ``ndarray::Array<std::uint16_t,1>``
     - Yes
     - Yes
     - Yes
     - ``operator[]`` returns an ``ndarray::ArrayRef``.
   * - ``Array<int>``
     - ``"ArrayI"``
     -
     - ``ndarray::Array<int,1>``
     - Yes
     - Yes
     - Yes
     - ``operator[]`` returns an ``ndarray::ArrayRef``.
   * - ``Array<float>``
     - ``"ArrayF"``
     -
     - ``ndarray::Array<float,1>``
     - Yes
     - Yes
     - Yes
     - ``operator[]`` returns an ``ndarray::ArrayRef``.
   * - ``Array<double>``
     - ``"ArrayD"``
     -
     - ``ndarray::Array<double,1>``
     - Yes
     - Yes
     - Yes
     - ``operator[]`` returns an ``ndarray::ArrayRef``.

Compound values, such as points, moments, and covariance matrices, are stored as multiple scalar fields, and accessed with functor keys (see :cpp:class:`FunctorKey`).
