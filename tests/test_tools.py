import json
import sys
from collections import Counter, namedtuple
from datetime import date

import pytest

from py2json import Ctor
from py2json.tools import _can_be_deconstructed, make_json_codec


def test_colon_path_parser_and_codec():
    codec = make_json_codec(path_parser=':')
    s = 'collections.namedtuple:Z.a'
    enc = codec.encode(s)
    # colon parser should convert into 'collections.namedtuple.Z.a'
    assert isinstance(enc, str) and 'collections.namedtuple' in enc


def test_codec_decode_fak():
    codec = make_json_codec()
    fak_expr = {'$fak': ('builtins.sum', ([1, 2, 3],))}
    assert codec.decode(fak_expr) == 6


_Point = namedtuple('_Point', 'x y')


@pytest.mark.parametrize(
    'obj',
    [
        [date(2020, 1, 2)],
        {'when': date(2020, 1, 2), 'n': 1},
        {'a': [{'b': date(2020, 1, 2)}, 'text', None]},
        [{1, 2}],
        [{_Point(1, 2)}],
        [b'bytes'],
    ],
)
def test_codec_encodes_what_containers_hold(obj):
    codec = make_json_codec()
    encoded = codec.encode(obj)
    assert codec.decode(json.loads(json.dumps(encoded))) == obj


def test_codec_encodes_arrays_in_containers():
    np = pytest.importorskip('numpy')
    codec = make_json_codec()
    encoded = codec.encode({'x': np.array([1, 2]), 'y': [np.array([3.5])]})
    decoded = codec.decode(json.loads(json.dumps(encoded)))
    assert isinstance(decoded['x'], np.ndarray) and decoded['x'].tolist() == [1, 2]
    assert isinstance(decoded['y'][0], np.ndarray) and decoded['y'][0].tolist() == [3.5]


def test_codec_passes_json_through_unchanged():
    obj = {'a': [1, 'x.y:z', None, True, {'b': 2.5}]}
    assert make_json_codec(path_parser=':').encode(obj) is obj


def test_objects_are_deconstructed_without_numpy(monkeypatch):
    monkeypatch.setitem(sys.modules, 'numpy', None)  # importing it raises ImportError
    encoded = Ctor.deconstruct(date(2020, 1, 2))
    assert Ctor.construct(json.loads(json.dumps(encoded))) == date(2020, 1, 2)


_HOLDS_ITSELF = [date(2020, 1, 2)]
_HOLDS_ITSELF.append(_HOLDS_ITSELF)


@pytest.mark.parametrize(
    'obj',
    [
        [_Point(1, date(2020, 1, 2))],
        {'count': Counter('aab'), 'when': date(2020, 1, 2)},
        {'CONSTRUCTOR': 'abc', 'when': date(2020, 1, 2)},
        _HOLDS_ITSELF,
    ],
    ids=['namedtuple', 'Counter', 'CONSTRUCTOR key', 'holds itself'],
)
def test_codec_leaves_what_it_could_not_put_together_again(obj):
    assert make_json_codec().encode(obj) is obj


def test_codec_leaves_fak_expressions():
    codec = make_json_codec()
    expression = {'$fak': ('builtins.str', [date(2020, 1, 2)])}
    assert codec.decode(codec.encode(expression)) == '2020-01-02'


@pytest.mark.parametrize('value', [1, date(2020, 1, 2)])
def test_codec_takes_deep_nesting(value):
    obj = value
    for _ in range(700):
        obj = [obj]
    encoded = make_json_codec().encode(obj)
    for _ in range(700):
        (encoded,) = encoded
    assert Ctor.construct(encoded) == value


def test_codec_checks_a_shared_container_once():
    obj = [date(2020, 1, 2)]
    for _ in range(200):  # 2 ** 200 ways lead to the date
        obj = [obj, obj]
    assert _can_be_deconstructed(obj)
