# py2json.ctor

Tools for serialization and deserialization by Andie

Ctor short for constructor.

The two main methods to be aware of are Ctor.deconstruct() and Ctor.construct(). Ideally, that’s all
you need to use to break down any object into an objest ready for json.dumps() and reconstruct back
to an equivalent object.

Include to_jdict() and from_jdict() for an easy way to make a custom class instance work with this.
Otherwise, it will attempt to pickle any unhandled types.

An example with numpy arrays:

```pycon
>>> import numpy as np
>>> a = np.array([range(i * 10, (i + 1) * 10) for i in range(10)])
>>> a_decon_ctor_dict = Ctor.deconstruct(a, validate_conversion=True, output_type=Ctor.CTOR_DICT)
>>> a_decon_jdict = Ctor.deconstruct(a, validate_conversion=True, output_type=Ctor.JSON_DICT)
>>> a_recon_from_ctor_dict = Ctor.construct(a_decon_ctor_dict)
>>> a_recon_from_jdict = Ctor.construct(a_decon_jdict)
>>> assert np.allclose(a, a_recon_from_ctor_dict, a_recon_from_jdict)
```

Another example not runnable, since dependent on some third party code

```pycon
>>> from audiostream2py import PyAudioSourceReader
>>> c = PyAudioSourceReader
>>> c_decon_ctor_dict = Ctor.deconstruct(c, validate_conversion=True, output_type=Ctor.CTOR_DICT)
>>> c_decon_jdict = Ctor.deconstruct(c, validate_conversion=True, output_type=Ctor.JSON_DICT)
>>> c_recon_from_ctor_dict = Ctor.construct(c_decon_ctor_dict)
>>> c_recon_from_jdict = Ctor.construct(c_decon_jdict)
>>> assert c == c_recon_from_jdict == c_recon_from_ctor_dict
```

The Design

`Ctor.deconstruct()` will traverse through objects supported by remap (list, tuple, dict, set)
to find objects foreign to json and deconstruct them using `Ctor.deconstruction_specs`.
Specified object are deconstructed into a CtorDict containing CONSTRUCTOR, ARGS, and KWARGS.

Converting a function to a CtorDict results in the CONSTRUCTOR as the Ctor deserializing method
and the ARGS as the import path of the deconstructed function.

```pycon
>>> from pprint import pprint
>>> from py2json.tests.test_ctor import add
>>> serialized = Ctor.deconstruct(add, validate_conversion=True, output_type=Ctor.CTOR_DICT)
>>> pprint(serialized, sort_dicts=False)
{'CONSTRUCTOR': <bound method Ctor._deserialize_ctor_from_jdict of <class 'py2json.ctor.Ctor'>>,
 'ARGS': [{'module': 'py2json.tests.test_ctor', 'name': 'add', 'attr': None}],
 'KWARGS': None}
```

By default, the output type is a json dict. The CONSTRUCTOR method is reduced to an import path.

```pycon
>>> serialized = Ctor.deconstruct(add, validate_conversion=True, output_type=Ctor.JSON_DICT)
>>> pprint(serialized, sort_dicts=False)
{'CONSTRUCTOR': {'module': 'py2json.ctor',
                 'name': 'Ctor',
                 'attr': '_deserialize_ctor_from_jdict'},
 'ARGS': [{'module': 'py2json.tests.test_ctor', 'name': 'add', 'attr': None}],
 'KWARGS': None}
```

Ideally, a custom class will include `to_jdict` and `from_jdict` methods

```pycon
>>> from py2json.tests.test_ctor import MockToJdict
>>> instance = MockToJdict('test_value')
>>> serialized = Ctor.deconstruct(instance, validate_conversion=True)
>>> pprint(serialized, sort_dicts=False)
{'CONSTRUCTOR': {'module': 'py2json.tests.test_ctor',
                 'name': 'MockToJdict',
                 'attr': 'from_jdict'},
 'ARGS': [{'value': 'test_value'}],
 'KWARGS': None}
```

As a fallback, dill is used when no matching deconstruction_specs is found.
`CtorException` is thrown if it fails.

```pycon
>>> from py2json.tests.test_ctor import MockClass
>>> instance = MockClass('test_value')
>>> serialized = Ctor.deconstruct(instance, validate_conversion=True)
>>> pprint(serialized, sort_dicts=False)
{'CONSTRUCTOR': {'module': 'ctor', 'name': 'dill_load_string', 'attr': None},
 'ARGS': ['Epy2json.tests.test_ctor       '
          'MockClass)}value
'
          'test_valuesb.'],
 'KWARGS': None}
```

Ctor.deconstruct will also check if the deconstructed args need to be deconstructed as well.
In this example, the object deconstructs with ARGS that also contain to_jdict/from_jdict

```pycon
>>> from py2json.tests.test_ctor import MockToJdict
>>> instance = MockToJdict([MockToJdict('test_value')])
>>> serialized = Ctor.deconstruct(instance, validate_conversion=True)
>>> pprint(serialized, sort_dicts=False)
{'CONSTRUCTOR': {'module': 'py2json.tests.test_ctor',
                 'name': 'MockToJdict',
                 'attr': 'from_jdict'},
 'ARGS': [{'value': [{'CONSTRUCTOR': {'module': 'py2json.tests.test_ctor',
                                      'name': 'MockToJdict',
                                      'attr': 'from_jdict'},
                      'ARGS': [{'value': 'test_value'}],
                      'KWARGS': None}]}],
 'KWARGS': None}
```

In this example, the partial function deconstructs with ARGS that also contain a function

```pycon
>>> from functools import partial
>>> partial_func = partial(add, 1, b=2)
>>> serialized = Ctor.deconstruct(partial_func, validate_conversion=True, output_type=Ctor.CTOR_DICT)
>>> pprint(serialized, sort_dicts=False)
{'CONSTRUCTOR': <class 'functools.partial'>,
 'ARGS': [{'CONSTRUCTOR': {'module': 'py2json.ctor',
                           'name': 'Ctor',
                           'attr': '_deserialize_ctor_from_jdict'},
           'ARGS': [{'module': 'py2json.tests.test_ctor',
                     'name': 'add',
                     'attr': None}],
           'KWARGS': None},
          1],
 'KWARGS': {'b': 2}}
```

Function calls can also be serialized

```pycon
>>> import posixpath
>>> ctor_jdict = Ctor.to_ctor_dict(constructor=posixpath.join, args=['I', 'am', 'a', 'filepath'])
>>> pprint(ctor_jdict, sort_dicts=False)
{'CONSTRUCTOR': {'module': 'posixpath', 'name': 'join', 'attr': None},
 'ARGS': ['I', 'am', 'a', 'filepath'],
 'KWARGS': {}}
>>> Ctor.construct(ctor_jdict)
'I/am/a/filepath'
```

You can pass args

```pycon
>>> from collections import namedtuple
>>> ctor_jdict = Ctor.to_ctor_dict(namedtuple, args=('A', 'x y z'))
>>> pprint(ctor_jdict, sort_dicts=False)
{'CONSTRUCTOR': {'module': 'collections', 'name': 'namedtuple', 'attr': None},
 'ARGS': ('A', 'x y z'),
 'KWARGS': {}}
>>> A = Ctor.construct(ctor_jdict)
>>> A('no', 'defaults', 'here')
A(x='no', y='defaults', z='here')
```

…or kwargs

```pycon
>>> ctor_jdict = Ctor.to_ctor_dict(namedtuple, kwargs={'typename': 'A', 'field_names': 'x y z'})
>>> pprint(ctor_jdict, sort_dicts=False)
{'CONSTRUCTOR': {'module': 'collections', 'name': 'namedtuple', 'attr': None},
 'ARGS': [],
 'KWARGS': {'typename': 'A', 'field_names': 'x y z'}}
>>> A = Ctor.construct(ctor_jdict)
>>> A('no', 'defaults', 'here')
A(x='no', y='defaults', z='here')
```

…or both args and kwargs

```pycon
>>> ctor_jdict = Ctor.to_ctor_dict(namedtuple, ('A', 'x y z'), {'defaults': ('has', 'defaults')})
>>> pprint(ctor_jdict, sort_dicts=False)
{'CONSTRUCTOR': {'module': 'collections', 'name': 'namedtuple', 'attr': None},
 'ARGS': ('A', 'x y z'),
 'KWARGS': {'defaults': ('has', 'defaults')}}
>>> A = Ctor.construct(ctor_jdict)
>>> A('this one')
A(x='this one', y='has', z='defaults')
```

### Functions

| `dill_dump_string`(x)                         |    |
|-----------------------------------------------|----|
| `dill_load_string`(x)                         |    |
| `if_condition_return_action`(obj, ...)        |    |
| `is_ctor_jdict`(obj)                          |    |
| `mk_serializer_and_deserializer`(spec[, ...]) |    |
| `numpy_deconstruction_spec`()                 |    |

### Classes

| [`ConstructorJdict`](#py2json.ctor.ConstructorJdict)             |                                                                                                                                                                     |
|-------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`Ctor`](#py2json.ctor.Ctor)([deconstruction_specs]) | A Base class for serializing any object                                                                                                                             |
| [`CtorDict`](#py2json.ctor.CtorDict)                     |                                                                                                                                                                     |
| `CtorNames`()                                                                 |                                                                                                                                                                     |
| [`classproperty`](#py2json.ctor.classproperty)(fget)          | Similar to @property decorator except for classes instead of class instances When the class is instantiated, the property is converted to a normal property object. |

### Exceptions

| [`CtorException`](#py2json.ctor.CtorException)   |    |
|------------------------------------------------------------------|----|

### *class* py2json.ctor.ConstructorJdict

Bases: [`TypedDict`](https://docs.python.org/3/library/typing.html#typing.TypedDict)

### *class* py2json.ctor.Ctor(deconstruction_specs=None)

Bases: `CtorNames`

A Base class for serializing any object

#### *classmethod* add_deconstruction_spec(\*specs)

Create a new Ctor class with additional deconstruction specs

* **Parameters:**
  **specs** – one or more deconstruction specs
* **Returns:**
  Ctor instance

#### *classmethod* construct(obj)

Construct ctor objs. Return obj with no action if obj is str, int, float, bool, or None.

```pycon
>>> from pprint import pprint
>>> from py2json.tests.test_ctor import add
>>> serialized = Ctor.deconstruct(add, validate_conversion=True, output_type=Ctor.CTOR_DICT)
>>> pprint(serialized, sort_dicts=False)
{'CONSTRUCTOR': <bound method Ctor._deserialize_ctor_from_jdict of <class 'py2json.ctor.Ctor'>>,
 'ARGS': [{'module': 'py2json.tests.test_ctor', 'name': 'add', 'attr': None}],
 'KWARGS': None}
>>> assert Ctor.construct(serialized) == add
```

* **Parameters:**
  **obj** – ctor_dict or jdict
* **Returns:**
  remap obj with constructed ctor_dicts

#### *classmethod* deconstruct(obj, validate_conversion=False, output_type='jdict')

Remap a nested structure by deconstructing nodes of non-basic types into ctor_dicts using the deconstruction_specs

```pycon
>>> from pprint import pprint
>>> from py2json.tests.test_ctor import add
>>> serialized = Ctor.deconstruct(add, validate_conversion=True, output_type=Ctor.CTOR_DICT)
>>> pprint(serialized, sort_dicts=False)
{'CONSTRUCTOR': <bound method Ctor._deserialize_ctor_from_jdict of <class 'py2json.ctor.Ctor'>>,
 'ARGS': [{'module': 'py2json.tests.test_ctor', 'name': 'add', 'attr': None}],
 'KWARGS': None}
```

* **Parameters:**
  * **obj** – any object containing only basic types and those described in the deconstruction_specs
  * **validate_conversion** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – [boolean] True to compare obj to reconstructed ctor_dict. False to skip validation
  * **output_type** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Ctor.JSON_DICT or Ctor.CTOR_DICT
* **Returns:**
  remapped obj

#### *classmethod* deserializer(ctor_jdict)

Search ctor_jdict and replace any Ctor.CONSTRUCTOR nodes with a module object callable

* **Parameters:**
  **ctor_jdict** – A jsonized ctor_dict or Dict containing nested jsonized ctor_dicts
* **Returns:**

#### *classmethod* is_python_to_json_basic_type(obj)

Check if JSONEncoder supports the object type by default.

* **Parameters:**
  **obj** – any
* **Returns:**
  boolean

#### *classmethod* mk_class_serializable(klass=None, `*`, obj_to_constructor=None, obj_to_args=None, obj_to_kwargs=None, validate_conversion=None)

Decorator to make a class serializable.

* **Parameters:**
  * **klass** ([`type`](https://docs.python.org/3/builtins/functions.html#type)) – Class to make serializable
  * **obj_to_constructor** ([`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)) – Convert instance obj to constructor, defaults to None
  * **obj_to_args** ([`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)], [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Convert instance obj to args for constructor, defaults to None
  * **obj_to_kwargs** ([`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)], [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Convert instance obj to kwargs for constructor, defaults to None
  * **validate_conversion** ([`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any), [`CtorDict`](#py2json.ctor.CtorDict)], [`bool`](https://docs.python.org/3/builtins/functions.html#bool)]) – Validate conversion from obj to ctor_dict, defaults to None
* **Returns:**
  klass

#### *classmethod* serializer(ctor_pydict)

Search ctor_pydict and replace any Ctor.CONSTRUCTOR nodes with a JSON equivalent

* **Parameters:**
  **ctor_pydict** – A ctor_dict or Dict containing nested ctor_dicts
* **Returns:**
  jsonizeable ctor_jdict

#### *classmethod* to_ctor_dict(constructor, args=Sentinel('NOT_SET'), kwargs=Sentinel('NOT_SET'), `*`, output_type='jdict')

Function calls can also be serialized

```pycon
>>> from pprint import pprint
>>> from collections import namedtuple
>>> ctor_jdict = Ctor.to_ctor_dict(namedtuple, ('A', 'x y z'), {'defaults': ('has', 'defaults')})
>>> pprint(ctor_jdict, sort_dicts=False)
{'CONSTRUCTOR': {'module': 'collections', 'name': 'namedtuple', 'attr': None},
 'ARGS': ('A', 'x y z'),
 'KWARGS': {'defaults': ('has', 'defaults')}}
>>> A = Ctor.construct(ctor_jdict)
>>> A('this one')
A(x='this one', y='has', z='defaults')
```

* **Parameters:**
  * **constructor** ([`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)) – callable
  * **args** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`list`](https://docs.python.org/3/builtins/stdtypes.html#list), [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)]) – args passed to callable
  * **kwargs** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – kwargs passed to callable
  * **output_type** – JSON_DICT or CTOR_DICT
* **Return type:**
  [`CtorDict`](#py2json.ctor.CtorDict)
* **Returns:**
  CtorDict ready to be constructed with Ctor.construct()

### *class* py2json.ctor.CtorDict

Bases: [`TypedDict`](https://docs.python.org/3/library/typing.html#typing.TypedDict)

### *exception* py2json.ctor.CtorException

Bases: [`ValueError`](https://docs.python.org/3/builtins/exceptions.html#ValueError)

### *class* py2json.ctor.classproperty(fget)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Similar to @property decorator except for classes instead of class instances
When the class is instantiated, the property is converted to a normal property object.

```pycon
>>> class Test:
...     @classproperty
...     def a(cls):
...         return 1
...
...     @property
...     def b(self):
...         return 2
>>> Test.a + 1
2
>>> Test.b + 1  # Throws TypeError because Test.b is a "property" object until the class is instantiated.
Traceback (most recent call last):
    ...
TypeError: unsupported operand type(s) for +: 'property' and 'int'
```
