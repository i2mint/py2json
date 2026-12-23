# py2json.obj2dict

Utils to encode python object information as a dict

### Functions

| [`func_info_dict`](#py2json.obj2dict.func_info_dict)(func, \*[, name, signature])       | Returns a dict of information about a function.        |
|----------------------------------------------------------------------------------------------------|--------------------------------------------------------|
| [`func_to_parameters_dict`](#py2json.obj2dict.func_to_parameters_dict)(func, \*[, kind, ...])    | Returns a jsonizable dict of a signature's parameters. |
| [`items_with_transformed_keys`](#py2json.obj2dict.items_with_transformed_keys)(d[, key_trans, ...])  | A generator of (transformed_key, value) items.         |
| `kind_of_obj`(obj)                                                                                 |                                                        |
| `kind_of_type`(obj_type)                                                                           |                                                        |
| `no_dunder_filt`(attr)                                                                             |                                                        |
| [`signature_to_dict`](#py2json.obj2dict.signature_to_dict)(func, \*[, kind, default, ...]) | Returns a dict version of the signature.               |

### Classes

| `ApplyDictOf`()                                                                                   |    |
|---------------------------------------------------------------------------------------------------|----|
| [`Obj2Dict`](#py2json.obj2dict.Obj2Dict)([to_data_for_kind, from_data_for_kind]) |    |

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
