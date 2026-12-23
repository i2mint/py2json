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

| [`make_json_codec`](#py2json.tools.make_json_codec)(\*[, func_loader, path_parser])   | Factory for a Codec configured with a func_loader and path protocol.   |
|----------------------------------------------------------------------------------------------------|------------------------------------------------------------------------|

### Classes

| [`JsonCodec`](#py2json.tools.JsonCodec)(\*[, func_loader, path_parser])   | A tiny codec that converts Python -> JSON-friendly dicts and back.   |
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
  [`JsonCodec`](#py2json.tools.JsonCodec)
