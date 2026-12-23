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
| [`dflt_func_loader`](#py2json.fakit.dflt_func_loader)(f)                   | Loads and returns the function referenced by f, which could be a callable or a DOTPATH_TO_MODULE.FUNC_NAME dotpath string to one, or a pipeline of these. |
| [`dotpath_to_func`](#py2json.fakit.dotpath_to_func)(dotpath)              | Loads and returns the function referenced by f, which could be a callable or a DOTPATH_TO_MODULE.FUNC_NAME dotpath string to one.                         |
| [`dotpath_to_obj`](#py2json.fakit.dotpath_to_obj)(dotpath)               | Loads and returns the object referenced by the string DOTPATH_TO_MODULE.OBJ_NAME                                                                          |
| `extract_and_load`(fak[, func_loader])                                                 |                                                                                                                                                           |
| [`extract_fak`](#py2json.fakit.extract_fak)(fak)                      | Extracts the (raw) (f, a, k) triple from a dict or tuple/list fak.                                                                                        |
| [`fakit`](#py2json.fakit.fakit)(fak[, func_loader])             | Execute a fak with given (f, a, k) tuple or {f: f, a: a, k: k} dict, and a function loader.                                                               |
| `fakit_if_marked_for_it`(x[, func_loader])                                             |                                                                                                                                                           |
| `func_to_dotpath`(func)                                                                |                                                                                                                                                           |
| [`getenv`](#py2json.fakit.getenv)(name[, default])               | Like os.getenv, but removes a suffix r character if present (problem with some env var systems)                                                           |
| `is_valid_fak`(fak)                                                                    |                                                                                                                                                           |
| [`obj_to_dotpath`](#py2json.fakit.obj_to_dotpath)(obj)                   | Get the dotpath reference for an object                                                                                                                   |
| [`refakit`](#py2json.fakit.refakit)(x[, func_loader, max_levels]) | Fakit recursively looking for nested {'$fak': ...} specifications of python objects                                                                       |
| [`validate_fak`](#py2json.fakit.validate_fak)(fak)                     | Returns the input iff (f, a, k) could be extracted and validated from input fak                                                                           |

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
