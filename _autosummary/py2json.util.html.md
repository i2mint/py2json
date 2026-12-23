# py2json.util

py2json utils functions and other helpers

### Functions

| `catch_errors`([errors, on_error])                                                                   |                                                                                         |
|------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------|
| [`compose`](#py2json.util.compose)(\*functions)                                | Make a function that is the composition of the input functions                          |
| [`ignore_warnings`](#py2json.util.ignore_warnings)(func)                               | Couldn't make this work                                                                 |
| `is_not_none`(x)                                                                                     |                                                                                         |
| [`is_types_spec`](#py2json.util.is_types_spec)(types)                                | Returns True iff input types is a type or an iterable of types                          |
| [`is_valid_kwargs`](#py2json.util.is_valid_kwargs)(func, kwargs)                       | Test if kwargs constitute a valid input for func simply by trying `func(**kwargs)` out. |
| [`missing_args_func`](#py2json.util.missing_args_func)([func_to_kwargs, ignore])         | Returns a function that returns a set of missing arg names.                             |
| [`mk_func_to_kwargs_from_a_val_for_argname_map`](#py2json.util.mk_func_to_kwargs_from_a_val_for_argname_map)([...]) | Returns a function func_to_kwargs that returns kwargs for a given callable func.        |
| [`mk_isinstance_cond`](#py2json.util.mk_isinstance_cond)(types)                           | Makes a boolean function that verifies if objects are of a target type (or types)       |
| [`mk_scan_mapper`](#py2json.util.mk_scan_mapper)(condition_map[, dflt])               | Make function implementing an if/elif/.../else logic from a {bool_func: x, ...} map     |
| [`partial_positionals`](#py2json.util.partial_positionals)(func, fix_args, \*\*fix_kwargs) | Like functools.partial, but with positionals as well                                    |
| [`types_map_to_scan_mapper`](#py2json.util.types_map_to_scan_mapper)(types_map[, dflt])         | Make function implementing an if/elif/.../else logic from a {type(s): x, ...} map.      |
| [`types_to_cond`](#py2json.util.types_to_cond)(types_map)                            | Convert a {type(s): x, ...} map into a {is_of_that_type: x, ...} map                    |

### Classes

| [`LiteralVal`](#py2json.util.LiteralVal)(obj)   |    |
|--------------------------------------------------------------------|----|
| [`Nones`](#py2json.util.Nones)(n_items)    |    |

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
