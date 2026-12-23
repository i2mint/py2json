> built 2026-12-23 21:35 UTC from 50aa336 (master) · py2json 0.1.29. Details: build_info.json

# index.html.md

# py2json

A small toolkit to help serialize Python objects and callable references into JSON-friendly representations and reconstruct them. It provides:

- `Ctor` — deconstruct/construct objects via a CONSTRUCTOR/ARGS/KWARGS dict representation.
- `fakit` — a lightweight mini-language to express function calls (f, a, k) and execute them.
- dotpath helpers — `obj_to_dotpath` and `dotpath_to_obj` for resolving dotted references.
- helpers to extract function metadata (`obj2dict.func_info_dict`) and a JSON encoder that
  understands numpy and bytes.

# Quick examples

`py2json` provides a small `JsonCodec` and `make_json_codec` factory that wire
`Ctor` and `fakit` into a compact encode/decode interface. Instead of forcing
you to pick from fixed protocol names, the factory accepts a `path_parser`
argument which is either a callable `Callable[[str], str]` or a string used as
the separator between module and object parts (default is ‘.’).

This lets you support styles such as:

- dotted: `package.module.attr` (default, `path_parser='.'`)
- colon: `package.module:Class.attr` (`path_parser=':'`)

The codec normalizes path strings via the `path_parser` and evaluates `$fak`
expressions via `refakit` (with an injectable `func_loader` for whitelisting).

Example (colon separator):

```py
from py2json import make_json_codec

codec = make_json_codec(path_parser=":")
encoded = codec.encode("collections.namedtuple:MyTuple")
decoded = codec.decode(encoded)
```

Tools for json serialization of python objects

## A peep a bit deeper

The `JsonCodec` instance that `make_json_codec` returns uses `Ctor` and `fakit`.
Let’s have a quick peep at those.

Create a `namedtuple` using `Ctor` and instantiate it:

```py
from py2json.ctor import Ctor
from collections import namedtuple

ctor_jdict = Ctor.to_ctor_dict(namedtuple, args=("A", "x y z"))
A = Ctor.construct(ctor_jdict)
inst = A("one", "two", "three")
```

Use `fakit` to express and run a call given a dotted path:

```py
from py2json.fakit import fakit

fakit({"f": "os.path.join", "a": ["I", "am", "a", "filepath"]})
```

Resolve dotted references and round-trip:

```py
from py2json.fakit import obj_to_dotpath, dotpath_to_obj
from inspect import Signature

dot = obj_to_dotpath(Signature.replace)
assert dotpath_to_obj(dot) is Signature.replace
```

## Notes

- `Ctor` will serialize callables to a JSON-friendly jdict with keys `{module, name, attr}` and
  can `construct` them back into callables or instantiated objects.
- `fakit` accepts either a callable, a dotted string, or a small structure `(f, a, k)` and
  uses a configurable `func_loader` to resolve `f`. For security, supply a whitelist `func_loader`.

See `misc/py2json_wip.ipynb` for runnable demos.

# Why py2json?

Here we tackle the problem of serializing a python object into a json.

Json is a convenient choice for web request responses or working with mongoDB for instance.

It is usually understood that we serialize an object to be able to deserialize it to recover the original object: Implicit in this is some definition of equality, which is not as trivial as it may seem. Usually **some** aspects of the deserialized object will be different, so we need to be clear on what should be the same.

For example, we probably don’t care if the address of the deserialized object is different. But we probably care that it’s key attributes are the same.

What should guide us in deciding what aspects of an object should be recovered?

Behavior.

The only value of an object is behavior that will ensue. This may be the behavior of all or some of the methods of a serialized instance, or the behavior of some other functions that will depend on the deserialized object.

Our approach to converting a python object to a json will touch on some i2i cornerstones that are more general: Conversion and contextualization.

## Behavior equivalence: What do we need an object to have?

Say we are given the code below.

```python
def func(obj):
    return obj.a + obj.b


class A:
    e = 2

    def __init__(self, a=0, b=0, c=1, d=10):
        self.a = a
        self.b = b
        self.c = c
        self.d = d

    def target_func(self, x=3):
        t = func(self)
        tt = self.other_method(t)
        return x * tt / self.e

    def other_method(self, x=1):
        return self.c * x
```

Which we use to make the following object

```python
obj = A(a=2, b=3)
```

Say we want to json-serialize this so that a deserialized object `dobj` is such that for all valid `obj`, resulting `dobj`, and valid `x` input:

```default
obj.target_func(x) == A.target_func(obj, x) == A.target_func(dobj, x)
```

The first equality is just a reminder of a python equivalence.
The second equality is really what we’re after.

When this is true, we’ll say that `obj` and `dobj` are equivalent on `A.target_func` – or just “equivalent” when the function(s) it should be equivalent is clear.

To satisfy this equality we need `dobj` to:

- Contain all the attributes it needs to be able to compute the `A.target_func` function – which means all the expressions contained in that function or, recursively, any functions it calls.
- Such that the values of a same attribute of `obj` and `dobj` are equivalent (over the functions in the call try of the target function that involve these attributes.

Let’s have a manual look at it.
First, you need to compute `func(self)`, which will require the attributes `a` and `b`.
Secondly, you’ll meed to computer `other_method`, which uses attribute `c`.
Finally, the last expression, `x * tt / self.e` uses the attribute `e`.

So what we need to make sure we serialize the attributes: `{'a', 'b', 'c', 'e'}`.

That wasn’t too hard. But it could get convoluted. Either way, we really should use computers for such boring tasks!

That’s something `py2json` would like to help you with.


# api.html.md

# API reference

| [`py2json`](_autosummary/py2json.html.md#module-py2json)   | f   |
|---------------------------------------------------------------------------|-----|


# _autosummary/py2json.html.md

# py2json

f

### Modules

| [`ctor`](_autosummary/py2json.ctor.html.md#module-py2json.ctor)         | Tools for serialization and deserialization by Andie                        |
|-----------------------------------------------------------------------------------|-----------------------------------------------------------------------------|
| [`fakit`](_autosummary/py2json.fakit.html.md#module-py2json.fakit)       | A general language for json-serialization of a function call.               |
| [`inspire`](_autosummary/py2json.inspire.html.md#module-py2json.inspire)   | Just some code to inspire the actual code you want to write                 |
| [`obj2dict`](_autosummary/py2json.obj2dict.html.md#module-py2json.obj2dict) | Utils to encode python object information as a dict                         |
| [`tools`](_autosummary/py2json.tools.html.md#module-py2json.tools)       | Higher-level tools to create python<->json codecs using py2json primitives. |
| [`util`](_autosummary/py2json.util.html.md#module-py2json.util)         | py2json utils functions and other helpers                                   |
| [`w_glom`](_autosummary/py2json.w_glom.html.md#module-py2json.w_glom)     | Navigation and serialization of objects using glom                          |


# _autosummary/py2json.ctor.html.md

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

| [`ConstructorJdict`](_autosummary/py2json.ctor.html.md#py2json.ctor.ConstructorJdict)             |                                                                                                                                                                     |
|-------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`Ctor`](_autosummary/py2json.ctor.html.md#py2json.ctor.Ctor)([deconstruction_specs]) | A Base class for serializing any object                                                                                                                             |
| [`CtorDict`](_autosummary/py2json.ctor.html.md#py2json.ctor.CtorDict)                     |                                                                                                                                                                     |
| `CtorNames`()                                                                 |                                                                                                                                                                     |
| [`classproperty`](_autosummary/py2json.ctor.html.md#py2json.ctor.classproperty)(fget)          | Similar to @property decorator except for classes instead of class instances When the class is instantiated, the property is converted to a normal property object. |

### Exceptions

| [`CtorException`](_autosummary/py2json.ctor.html.md#py2json.ctor.CtorException)   |    |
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
  * **validate_conversion** ([`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any), [`CtorDict`](_autosummary/py2json.ctor.html.md#py2json.ctor.CtorDict)], [`bool`](https://docs.python.org/3/builtins/functions.html#bool)]) – Validate conversion from obj to ctor_dict, defaults to None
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
  [`CtorDict`](_autosummary/py2json.ctor.html.md#py2json.ctor.CtorDict)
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


# _autosummary/py2json.fakit.html.md

# py2json.fakit

A general language for json-serialization of a function call.

- Any construction of a python object needs to go through a function call that makes it so
  this approach is general.
- It’s also simple at its base, but open (and intended for) extensions to specialize
  and compress the language as well as add layers for security.

#### NOTE
“fakit” can be pronounced with the “a” as in “bake” or a

### Functions

| `assert_callable`(f)                                                                   |                                                                                                                                                           |
|----------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`dflt_func_loader`](_autosummary/py2json.fakit.html.md#py2json.fakit.dflt_func_loader)(f)                   | Loads and returns the function referenced by f, which could be a callable or a DOTPATH_TO_MODULE.FUNC_NAME dotpath string to one, or a pipeline of these. |
| [`dotpath_to_func`](_autosummary/py2json.fakit.html.md#py2json.fakit.dotpath_to_func)(dotpath)              | Loads and returns the function referenced by f, which could be a callable or a DOTPATH_TO_MODULE.FUNC_NAME dotpath string to one.                         |
| [`dotpath_to_obj`](_autosummary/py2json.fakit.html.md#py2json.fakit.dotpath_to_obj)(dotpath)               | Loads and returns the object referenced by the string DOTPATH_TO_MODULE.OBJ_NAME                                                                          |
| `extract_and_load`(fak[, func_loader])                                                 |                                                                                                                                                           |
| [`extract_fak`](_autosummary/py2json.fakit.html.md#py2json.fakit.extract_fak)(fak)                      | Extracts the (raw) (f, a, k) triple from a dict or tuple/list fak.                                                                                        |
| [`fakit`](_autosummary/py2json.fakit.html.md#py2json.fakit.fakit)(fak[, func_loader])             | Execute a fak with given (f, a, k) tuple or {f: f, a: a, k: k} dict, and a function loader.                                                               |
| `fakit_if_marked_for_it`(x[, func_loader])                                             |                                                                                                                                                           |
| `func_to_dotpath`(func)                                                                |                                                                                                                                                           |
| [`getenv`](_autosummary/py2json.fakit.html.md#py2json.fakit.getenv)(name[, default])               | Like os.getenv, but removes a suffix r character if present (problem with some env var systems)                                                           |
| `is_valid_fak`(fak)                                                                    |                                                                                                                                                           |
| [`obj_to_dotpath`](_autosummary/py2json.fakit.html.md#py2json.fakit.obj_to_dotpath)(obj)                   | Get the dotpath reference for an object                                                                                                                   |
| [`refakit`](_autosummary/py2json.fakit.html.md#py2json.fakit.refakit)(x[, func_loader, max_levels]) | Fakit recursively looking for nested {'$fak': ...} specifications of python objects                                                                       |
| [`validate_fak`](_autosummary/py2json.fakit.html.md#py2json.fakit.validate_fak)(fak)                     | Returns the input iff (f, a, k) could be extracted and validated from input fak                                                                           |

### py2json.fakit.dflt_func_loader(f)

Loads and returns the function referenced by f,
which could be a callable or a DOTPATH_TO_MODULE.FUNC_NAME dotpath string to one,
or a pipeline of these.

* **Return type:**
  `callable`

### py2json.fakit.dotpath_to_func(dotpath)

Loads and returns the function referenced by f,
which could be a callable or a DOTPATH_TO_MODULE.FUNC_NAME dotpath string to one.

```pycon
>>> f = dotpath_to_func('posixpath.join')
>>> assert callable(f)  # I got a callable!
>>> assert f.__name__ == 'join'  # and indeed, it's name is join
>>> from inspect import signature
>>> signature(f)  # and it's signature is indeed that of posixpath.join:
<Signature (a, *p)>
>>>
>>> # and just for fun...
>>> assert signature(dotpath_to_func('inspect.signature')) == signature(signature)
```

dotpath_to_func is the inverse of func_to_dotpath

```pycon
>>> assert dotpath_to_func(func_to_dotpath(signature)) == signature
```

* **Return type:**
  `callable`

### py2json.fakit.dotpath_to_obj(dotpath)

Loads and returns the object referenced by the string DOTPATH_TO_MODULE.OBJ_NAME

### py2json.fakit.extract_fak(fak)

Extracts the (raw) (f, a, k) triple from a dict or tuple/list fak.
Also asserts the validity of input fak.

```pycon
>>> extract_fak(('func', (1, 2), {'keyword': 3}))
('func', (1, 2), {'keyword': 3})
```

If fak has only two input items and the second is a dict, the second output will be an empty
tuple.

```pycon
>>> extract_fak(('func', {'keyword': 3}))
('func', (), {'keyword': 3})
```

If fak has only two input items and the second is a tuple, the second output will be an empty
dict.

```pycon
>>> extract_fak(['func', (1, 2)])
('func', (1, 2), {})
```

If you only have only one element in your list/tuple input…

```pycon
>>> extract_fak(['func'])
('func', (), {})
```

If your input is a dict

```pycon
>>> extract_fak({'f': 'func', 'a': (1, 2), 'k': {'keyword': 3}})
('func', (1, 2), {'keyword': 3})
>>> extract_fak({'f': 'func', 'k': {'keyword': 3}})
('func', (), {'keyword': 3})
>>> extract_fak({'f': 'func', 'a': (1, 2)})
('func', (1, 2), {})
```

### py2json.fakit.fakit(fak, func_loader=<function dflt_func_loader>)

Execute a fak with given (f, a, k) tuple or {f: f, a: a, k: k} dict, and a function loader.

Essentially returns `func_loader(f)(*a, **k)` where `(f, a, k)` are flexibly specified by `fak`.

The `func_loader` is where you specify any validation of func specification and/or how to get
a callable from it.
The default `func_loader` will produce a callable from a dot path (e.g. `'os.path.join'`),
But note that the intended use is for the user to use their own `func_loader`.
The user should do this, amongst other things:

- For security purposes, like not allowing `subprocess.call` or such.
- For expressivity purposes, like to create their own domain specific mini-language

> that maps function specification to actual function.
* **Parameters:**
  * **fak** – A (f, a, k) specification. Could be a tuple or a dict (with ‘f’, ‘a’, ‘k’ keys). All
  * **optional.** (*but f are*)
  * **func_loader** – A function returning a function.
* **Returns:**
  A python object.

```pycon
>>> fak = {'f': 'os.path.join', 'a': ['I', 'am', 'a', 'filepath']}
>>> assert fakit(fak) == os.path.join('I', 'am', 'a', 'filepath')
```

```pycon
>>> A = fakit(['collections.namedtuple', ('A', 'x y z')])
>>> A('no', 'defaults', 'here')
A(x='no', y='defaults', z='here')
```

… you can also use a dict (which will be understood to be the keyword arguments (`**k`)):

```pycon
>>> A = fakit(['collections.namedtuple', {'typename': 'A', 'field_names': 'x y z'}])
>>> A('no', 'defaults', 'here')
A(x='no', y='defaults', z='here')
```

… or both:

```pycon
>>> A = fakit(['collections.namedtuple', ('A', 'x y z'), {'defaults': ('has', 'defaults')}])
>>> A('this one')
A(x='this one', y='has', z='defaults')
```

```pycon
>>> from inspect import signature
>>>
>>> A = fakit({'f': 'collections.namedtuple', 'a': ['A', 'x y z'], 'k': {'defaults': (2, 3)}})
>>> # A should be equivalent to `collections.namedtuple('A', 'x y z', defaults=(2, 3))`
>>> signature(A)
<Signature (x, y=2, z=3)>
>>> A(1)
A(x=1, y=2, z=3)
>>> A(42, z='forty two')
A(x=42, y=2, z='forty two')
```

```pycon
>>> def foo(x, y, z=3):
...     return x + y * z
>>> func_map = {
...     'foo': foo,
...     'bar': (lambda a, b='world': f"{a} {b}!"),
...     'sig': signature}
>>> from functools import partial
>>> call_func = partial(fakit, func_loader=func_map.get)
>>> call_func({'f': 'foo', 'a': (1, 10)})
31
```

Common gotcha: Forgetting that `a` is iterpreted as an iterable of function args. For example

```pycon
>>> fakit(('builtins.print', 'hello'))  # not correct
Traceback (most recent call last):
  ...
AssertionError: argument specs should be dict, tuple, or list
>>> fakit(('builtins.print', ['hello']))  # correct
hello
```

```pycon
>>> fakit(('builtins.sum', [1, 2, 3]))  # not correct
Traceback (most recent call last):
  ...
TypeError: sum() takes at most 2 arguments (3 given)
>>> fakit(('builtins.sum', ([1, 2, 3],)))  # correct
6
```

### py2json.fakit.getenv(name, default=None)

Like os.getenv, but removes a suffix r character if present (problem with some env var
systems)

### py2json.fakit.obj_to_dotpath(obj)

Get the dotpath reference for an object

```pycon
>>> from inspect import Signature
>>> obj_to_dotpath(Signature.replace)
'inspect.Signature.replace'
>>> # note that below, it's not a "full path"
>>> obj_to_dotpath(func_to_dotpath)[-21:]  # the :21 is because the full string is sys dependent
'fakit.func_to_dotpath'
```

func_to_dotpath is the inverse of dotpath_to_func

```pycon
>>> assert dotpath_to_obj(obj_to_dotpath(Signature.replace)) == Signature.replace
```

### py2json.fakit.refakit(x, func_loader=<function dflt_func_loader>, max_levels=inf)

Fakit recursively looking for nested {‘$fak’: …} specifications of python objects

* **Parameters:**
  * **x**
  * **func_loader**
* **Returns:**

```pycon
>>> t = {'$fak': ('builtins.sum', ([1,2,3],))}
>>> refakit(t)  # it works with one level
6
```

```pycon
>>> ttt = {'$fak': ('builtins.sum', ([t, t],))}
>>> refakit(ttt)
12
```

But this recursive interpretation of the the fakit elemnts in [t, t] would not
happen if we restricted the max_levels to be 2 for example.

The max levels is there to be able to specify that the refakit shouldn’t go too deep in
nested lists (and thus spare some computation.

#### SEE ALSO
`fakit`, the one level only version of `refakit`.

### py2json.fakit.validate_fak(fak)

Returns the input iff (f, a, k) could be extracted and validated from input fak


# _autosummary/py2json.inspire.html.md

# py2json.inspire

Just some code to inspire the actual code you want to write

### Modules

| [`func_serialization`](_autosummary/py2json.inspire.func_serialization.html.md#module-py2json.inspire.func_serialization)   | f   |
|-----------------------------------------------------------------------------------------------------------------|-----|


# _autosummary/py2json.inspire.func_serialization.html.md

# py2json.inspire.func_serialization

f

### Functions

| [`func_to_jdict`](_autosummary/py2json.inspire.func_serialization.html.md#py2json.inspire.func_serialization.func_to_jdict)(func)   |    |
|------------------------------------------------------------------------|----|
| [`jdict_to_func`](_autosummary/py2json.inspire.func_serialization.html.md#py2json.inspire.func_serialization.jdict_to_func)(jdict)  |    |
| `test_this`()                                                          |    |

### py2json.inspire.func_serialization.func_to_jdict(func)

```pycon
>>> def multiplier(a, b):
...     return a * b
>>> jdict = func_to_jdict(multiplier)
>>> assert jdict == {'$py_source_lines': 'def multiplier(a, b):\n    return a * b\n'}
```

### py2json.inspire.func_serialization.jdict_to_func(jdict)

```pycon
>>> jdict = {'$py_source_lines': 'def multiplier(a, b):\n    return a * b\n'}
>>> deserialized_func = jdict_to_func(jdict)
>>> deserialized_func(7, 6)
42
```


# _autosummary/py2json.obj2dict.html.md

# py2json.obj2dict

Utils to encode python object information as a dict

### Functions

| [`func_info_dict`](_autosummary/py2json.obj2dict.html.md#py2json.obj2dict.func_info_dict)(func, \*[, name, signature])       | Returns a dict of information about a function.        |
|----------------------------------------------------------------------------------------------------|--------------------------------------------------------|
| [`func_to_parameters_dict`](_autosummary/py2json.obj2dict.html.md#py2json.obj2dict.func_to_parameters_dict)(func, \*[, kind, ...])    | Returns a jsonizable dict of a signature's parameters. |
| [`items_with_transformed_keys`](_autosummary/py2json.obj2dict.html.md#py2json.obj2dict.items_with_transformed_keys)(d[, key_trans, ...])  | A generator of (transformed_key, value) items.         |
| `kind_of_obj`(obj)                                                                                 |                                                        |
| `kind_of_type`(obj_type)                                                                           |                                                        |
| `no_dunder_filt`(attr)                                                                             |                                                        |
| [`signature_to_dict`](_autosummary/py2json.obj2dict.html.md#py2json.obj2dict.signature_to_dict)(func, \*[, kind, default, ...]) | Returns a dict version of the signature.               |

### Classes

| `ApplyDictOf`()                                                                                   |    |
|---------------------------------------------------------------------------------------------------|----|
| [`Obj2Dict`](_autosummary/py2json.obj2dict.html.md#py2json.obj2dict.Obj2Dict)([to_data_for_kind, from_data_for_kind]) |    |

### *class* py2json.obj2dict.Obj2Dict(to_data_for_kind=None, from_data_for_kind=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

```pycon
>>> import numpy as np
>>>
>>> dc = Obj2Dict(
...     to_data_for_kind={
...         'numpy.ndarray': lambda obj: obj.tolist()
...     },
...     from_data_for_kind={
...         'numpy.ndarray': lambda data: np.array(data)
...     },
... )
>>>
>>> original_obj = np.array([2,4])
>>> kind, data = dc.kind_and_data_of_obj(original_obj)
>>> assert kind == 'numpy.ndarray'
>>> assert type(data) == list
>>> assert data == [2, 4]
>>>
>>> recovered_obj = dc.obj_of_kind_and_data(kind, data)
>>> assert type(original_obj) == type(recovered_obj)
>>> assert all(original_obj == recovered_obj)
>>>
>>> # But couldn't make it work (yet) with:
>>> from collections import Counter
>>>
>>> class A(object):
...     z = Counter({'n': 10, 'k': 5})
...     def __init__(self, x=(1,2,3), y=np.array([2,3,4]), z=None):
...         self.x = x
...         self._y = y
...         if z is not None:
...             self.z = z
...     def __repr__(self):
...         return f"A(x={self.x}, y={self._y}, z={self.z})"
...
>>> dc = Obj2Dict(
...     to_data_for_kind={
...         'numpy.ndarray': lambda obj: obj.tolist(),
...         Counter: dict,
...     },
...     from_data_for_kind={
...         '__main__.A': A,
...         'numpy.ndarray': lambda data: np.array(data),
...         Counter: Counter
...     },
... )
```

### py2json.obj2dict.func_info_dict(func, \*, name=<function name_of_obj>, signature=<function <lambda>>, \*\*func_info_fields)

Returns a dict of information about a function.
By default, will include `name` and `signature` fields, is extensible to contain
any number of fields, simply by specifying extra `(field_name, field_func)` pairs.

Is meant to be used with `functools.partial` to create custom “info dict”
extractors.

```pycon
>>> def func(a, /, b, c=3, *, d: int = 4) -> int:
...     '''Docs of the func'''
...     return d + c * b ** a
>>> func_info_dict(func)
{'name': 'func',
'signature':
    {'parameters': [{'name': 'a'}, {'name': 'b'}, {'name': 'c'}, {'name': 'd'}]}}
```

```pycon
>>> from py2json.obj2dict import signature_to_dict
>>> from functools import partial
>>> _signature_to_dict = partial(signature_to_dict, kind=str, return_annotation=str)
>>>
>>> info_dict = func_info_dict(
...     func, signature=_signature_to_dict, doc=lambda x: x.__doc__
... ) == {
...     'name': 'func',
...     'signature': {
...         'parameters': [
...             {'name': 'a', 'kind': 'POSITIONAL_ONLY'},
...             {'name': 'b', 'kind': 'POSITIONAL_OR_KEYWORD'},
...             {'name': 'c', 'kind': 'POSITIONAL_OR_KEYWORD'},
...             {'name': 'd', 'kind': 'KEYWORD_ONLY'}],
...         'return_annotation': "<class 'int'>"
...     },
...     'doc': 'Docs of the func'
... }
```

### py2json.obj2dict.func_to_parameters_dict(func, `*`, kind=None, default=None, annotation=None)

Returns a jsonizable dict of a signature’s parameters.

By default it will only return names, but you can specify a (egress) function
for any attribute you want to have in your parameter dict (dict giving information
about each parameter in the signature).
For example, if you specify `kind=str`, the `kind` attribute of each parameter
will be included, as a string.

Similarly, you can specify that you want the default, as is, by specifying
`default=lambda x: x`. Note that for `default` and `annotation` you’ll only
get the field if it existed (i.e. the value was not `Parameter.empty`).
The reason for specifying `kind`, `default`, and `annotation` as functions
is that you can specify how you want to represent the value of each of these,
which is needed, for example, to make those values compliant to a targetted system.
For example, you can specify these functions so that the resulting dict is
jsonizable.

```pycon
>>> def func(a, /, b, c=3, *, d: int = 4):
...     pass
>>> func_to_parameters_dict(func)
[{'name': 'a'}, {'name': 'b'}, {'name': 'c'}, {'name': 'd'}]
>>> func_to_parameters_dict(func, kind=str)
[{'name': 'a', 'kind': 'POSITIONAL_ONLY'},
{'name': 'b', 'kind': 'POSITIONAL_OR_KEYWORD'},
{'name': 'c', 'kind': 'POSITIONAL_OR_KEYWORD'},
{'name': 'd', 'kind': 'KEYWORD_ONLY'}]
```

```pycon
>>> func_to_parameters_dict(
...    func, kind=str, default=lambda x: x, annotation=str
... )
[{'name': 'a', 'kind': 'POSITIONAL_ONLY'},
{'name': 'b', 'kind': 'POSITIONAL_OR_KEYWORD'},
{'name': 'c', 'kind': 'POSITIONAL_OR_KEYWORD', 'default': 3},
{'name': 'd',
'kind': 'KEYWORD_ONLY',
'default': 4,
'annotation': "<class 'int'>"}]
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### py2json.obj2dict.items_with_transformed_keys(d, key_trans=<function <lambda>>, key_cond=<function <lambda>>)

A generator of (transformed_key, value) items.

* **Parameters:**
  * **d** – dict (or mapping) to operate on
  * **key_trans** – Function that is applied to the key
  * **key_cond** – Function specifying whether to change the key or not
* **Returns:**
  A generator of (transformed_key, value)

```pycon
>>> d = {'a': 1, 2: 20}
>>> dict(items_with_transformed_keys(d, lambda x: x * 100, lambda x: isinstance(x, int)))
{'a': 1, 200: 20}
```

### py2json.obj2dict.signature_to_dict(func, `*`, kind=None, default=None, annotation=None, return_annotation=None)

Returns a dict version of the signature.
Includes “parameters” and “return_annotation” field (if requested and existing).

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)


# _autosummary/py2json.tools.html.md

# py2json.tools

Higher-level tools to create python<->json codecs using py2json primitives.

This module provides a small `Codec` object and `make_json_codec` factory to wire
py2json’s `Ctor` and `fakit` into a simple encode/decode interface. It also
offers configurable “path protocols” for how dotted references are expressed.

Design goals:

- Keep defaults simple: dotted paths resolved with `fakit.dotpath_to_obj`.
- Support alternative path formats (e.g. colon-separated `module:attr`).
- Use `Ctor.deconstruct`/`Ctor.construct` for python<->json conversions and
  `fakit.refakit` for evaluating $fak expressions.

### Functions

| [`make_json_codec`](_autosummary/py2json.tools.html.md#py2json.tools.make_json_codec)(\*[, func_loader, path_parser])   | Factory for a Codec configured with a func_loader and path protocol.   |
|----------------------------------------------------------------------------------------------------|------------------------------------------------------------------------|

### Classes

| [`JsonCodec`](_autosummary/py2json.tools.html.md#py2json.tools.JsonCodec)(\*[, func_loader, path_parser])   | A tiny codec that converts Python -> JSON-friendly dicts and back.   |
|----------------------------------------------------------------------------------------------|----------------------------------------------------------------------|

### *class* py2json.tools.JsonCodec(`*`, func_loader=None, path_parser='.')

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A tiny codec that converts Python -> JSON-friendly dicts and back.

encode(obj) -> jsonable
decode(j) -> python object

Options allow customizing the function loader used by `refakit` via
`func_loader` and a `path_parser` to normalize string references.

#### decode(j)

Decode a JSON-friendly structure back into Python.

Behaviour:

- If it’s a dict with the fak key (FAK), use refakit to evaluate it
  (respecting the provided func_loader).
- Otherwise, attempt to construct via `Ctor.construct`, which will
  handle nested ctor-jdicts produced by `Ctor.deconstruct`.

* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)

#### encode(obj)

Encode a Python object into a JSON-friendly structure.

For non-basic objects we delegate to `Ctor.deconstruct(..., output_type=Ctor.JSON_DICT)`.
So we do for a list, tuple or dict that holds some. What `json` can write as it
is passes through unchanged, and so do `$fak` expressions and containers that
`Ctor` could not put together again (namedtuples, for one).

* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)

### py2json.tools.make_json_codec(`*`, func_loader=None, path_parser='.')

Factory for a Codec configured with a func_loader and path protocol.

* **Parameters:**
  * **func_loader** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any)], [`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)]]) – Optional callable used by `refakit` to resolve function names.
  * **path_protocol** – ‘dot’ (default) or ‘colon’ — controls default path parsing.
  * **path_parser** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – optional custom parser for string references.
* **Return type:**
  [`JsonCodec`](_autosummary/py2json.tools.html.md#py2json.tools.JsonCodec)


# _autosummary/py2json.util.html.md

# py2json.util

py2json utils functions and other helpers

### Functions

| `catch_errors`([errors, on_error])                                                                   |                                                                                         |
|------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------|
| [`compose`](_autosummary/py2json.util.html.md#py2json.util.compose)(\*functions)                                | Make a function that is the composition of the input functions                          |
| [`ignore_warnings`](_autosummary/py2json.util.html.md#py2json.util.ignore_warnings)(func)                               | Couldn't make this work                                                                 |
| `is_not_none`(x)                                                                                     |                                                                                         |
| [`is_types_spec`](_autosummary/py2json.util.html.md#py2json.util.is_types_spec)(types)                                | Returns True iff input types is a type or an iterable of types                          |
| [`is_valid_kwargs`](_autosummary/py2json.util.html.md#py2json.util.is_valid_kwargs)(func, kwargs)                       | Test if kwargs constitute a valid input for func simply by trying `func(**kwargs)` out. |
| [`missing_args_func`](_autosummary/py2json.util.html.md#py2json.util.missing_args_func)([func_to_kwargs, ignore])         | Returns a function that returns a set of missing arg names.                             |
| [`mk_func_to_kwargs_from_a_val_for_argname_map`](_autosummary/py2json.util.html.md#py2json.util.mk_func_to_kwargs_from_a_val_for_argname_map)([...]) | Returns a function func_to_kwargs that returns kwargs for a given callable func.        |
| [`mk_isinstance_cond`](_autosummary/py2json.util.html.md#py2json.util.mk_isinstance_cond)(types)                           | Makes a boolean function that verifies if objects are of a target type (or types)       |
| [`mk_scan_mapper`](_autosummary/py2json.util.html.md#py2json.util.mk_scan_mapper)(condition_map[, dflt])               | Make function implementing an if/elif/.../else logic from a {bool_func: x, ...} map     |
| [`partial_positionals`](_autosummary/py2json.util.html.md#py2json.util.partial_positionals)(func, fix_args, \*\*fix_kwargs) | Like functools.partial, but with positionals as well                                    |
| [`types_map_to_scan_mapper`](_autosummary/py2json.util.html.md#py2json.util.types_map_to_scan_mapper)(types_map[, dflt])         | Make function implementing an if/elif/.../else logic from a {type(s): x, ...} map.      |
| [`types_to_cond`](_autosummary/py2json.util.html.md#py2json.util.types_to_cond)(types_map)                            | Convert a {type(s): x, ...} map into a {is_of_that_type: x, ...} map                    |

### Classes

| [`LiteralVal`](_autosummary/py2json.util.html.md#py2json.util.LiteralVal)(obj)   |    |
|--------------------------------------------------------------------|----|
| [`Nones`](_autosummary/py2json.util.html.md#py2json.util.Nones)(n_items)    |    |

### *class* py2json.util.LiteralVal(obj)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

### *class* py2json.util.Nones(n_items)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

```pycon
>>> x, y, z = Nones(3)
>>> x, y, z
(None, None, None)
>>> bool(Nones(3))
False
```

### py2json.util.compose(\*functions)

Make a function that is the composition of the input functions

### py2json.util.ignore_warnings(func)

Couldn’t make this work

### py2json.util.is_types_spec(types)

Returns True iff input types is a type or an iterable of types

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### py2json.util.is_valid_kwargs(func, kwargs)

Test if kwargs constitute a valid input for func simply by trying `func(**kwargs)` out.

* **Parameters:**
  * **func** – A callable
  * **kwargs** – A dict of keyword arguments
* **Returns:**
  True if, and only if `func(**kwargs)` doesn’t fail, and False if it does raise an Exception.

```pycon
>>> def f(a, b=1):
...     return a * b
>>> is_valid_kwargs(f, {'a': 10})
True
>>> is_valid_kwargs(f, {'a': 1, 'b': 10})
True
>>> is_valid_kwargs(f, {'b': 2, 'c': 4})  # c is not a valid argument name, so...
False
>>> is_valid_kwargs(f, {})  # a has no default value, so you need at least that argument, so...
False
```

### py2json.util.missing_args_func(func_to_kwargs=None, ignore=None)

Returns a function that returns a set of missing arg names.
Missing means that that the arg is required for a func (has no default)
and hasn’t been found by the func_to_kwargs policy.

The returned function can be used to diagnose the coverage of the func_to_kwargs policy,
or as a filter to find those functions that are not covered by the policy.

* **Parameters:**
  * **func_to_kwargs** – Callable that returns valid kwargs for a given func.
  * **ignore** – If not None, should be an iterable to names not to check
* **Returns:**
  A missing_args_func that returns a set of arg names that are missing.

```pycon
>>> from collections import namedtuple
>>> assert missing_args_func()(namedtuple) == {'field_names', 'typename'}
>>> func_to_kwargs = lambda f: {namedtuple: {'typename': 'Unspecified'}}.get(f, {})
>>>
>>> missing_args = missing_args_func(func_to_kwargs)
>>> missing_args(namedtuple)
{'field_names'}
>>> def foo(x=1, y=2): ...  # defaults cover all arguments
>>> assert list(filter(missing_args, (namedtuple, foo))) == [namedtuple]
```

### py2json.util.mk_func_to_kwargs_from_a_val_for_argname_map(val_for_argname=None)

Returns a function func_to_kwargs that returns kwargs for a given callable func.
The intent being that these kwargs can be used as valid inputs of func as such:

```text
func(**func_to_kwargs)
```

Does so by taking the intersection of those arguments of the func that don’t have defaults
and the input val_for_argname mapping.

Note that if no val_for_argname is given, or non matches the default-less arguments of func,
then {} is returned.

```pycon
>>> val_for_argname = {'typename': 'Unspecified', 'x': 0}
>>> func_to_kwargs = mk_func_to_kwargs_from_a_val_for_argname_map(val_for_argname)
>>> missing_args = missing_args_func(func_to_kwargs)
>>>
>>> from collections import namedtuple
>>> def foo(typename, x, y=2): ...
>>> def bar(x, z=None): ...
>>> assert missing_args(namedtuple) == {'field_names'}
>>> assert missing_args(foo) == set()
>>> assert missing_args(bar) == set()
>>> assert list(filter(missing_args, (namedtuple, foo, bar))) == [namedtuple]
```

### py2json.util.mk_isinstance_cond(types)

Makes a boolean function that verifies if objects are of a target type (or types)

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any)], [`bool`](https://docs.python.org/3/builtins/functions.html#bool)]

### py2json.util.mk_scan_mapper(condition_map, dflt=None)

Make function implementing an if/elif/…/else logic from a {bool_func: x, …} map

### py2json.util.partial_positionals(func, fix_args, \*\*fix_kwargs)

Like functools.partial, but with positionals as well

### py2json.util.types_map_to_scan_mapper(types_map, dflt=None)

Make function implementing an if/elif/…/else logic from a {type(s): x, …} map.
The returned mapper will be such that `mapper(obj)` will return a value x
according to the first `isinstance(obj, types)` check that is found in {types: x, …}
types_map.

```pycon
>>> mapper = types_map_to_scan_mapper({dict: 'a dict!', (list, tuple): 'list-like'},
...     dflt='nothing found')
>>> mapper({'a': 'dict'})
'a dict!'
>>> mapper((1, 2, 3))
'list-like'
>>> mapper(['a', 'list'])
'list-like'
>>> mapper(lambda x: x)  # a function: No match for that!
'nothing found'
>>> mapper(mapper)
'nothing found'
```

### py2json.util.types_to_cond(types_map)

Convert a {type(s): x, …} map into a {is_of_that_type: x, …} map


# _autosummary/py2json.w_glom.html.md

# py2json.w_glom

Navigation and serialization of objects using glom

### Functions

| `mk_serializer_and_deserializer`(spec[, ...])     |    |
|---------------------------------------------------|----|
| `mk_serializer_and_deserializer_for_kind`([kind]) |    |


# about-this-build.html.md

# About this build

This documentation was built on **2026-12-23 21:35 UTC** from commit 50aa336 on branch master, for **py2json 0.1.29** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 50aa3362fb484a205bfb3186c89b39a33ed45ac5 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/py2json        |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/py2json                                                                |
| Run          | 51443262136                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 50aa3362fb484a205bfb3186c89b39a33ed45ac5 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                           |
|---------------|---------------------------|
| theme         | auto (Sphinx theme furo)  |
| accent        | #006e51                   |
| api_generator | autosummary               |
| ignore        | tests/, scrap/, examples/ |
| agent_outputs | true                      |
| aggregates    | md                        |
| ai_artifacts  | true                      |

## Package on PyPI

Latest release: 0.1.29, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/py2json && cd py2json
git checkout 50aa3362fb484a205bfb3186c89b39a33ed45ac5
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).


