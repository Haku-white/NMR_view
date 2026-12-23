"""
プロジェクトファイル (.gpc / .saxs / .nmr) を安全に読み込むためのモジュール。

pickle.loads() はファイルの中身次第で任意のプログラムを実行できてしまうため、
アプリをWeb公開していると、細工したファイルをアップロードされるだけでサーバーが乗っ取られる恐れがある。
ここでは、プロジェクトの保存に実際に使われる型 (pandas の DataFrame、numpy の配列・数値、
Python の基本型) だけを復元できるようにした Unpickler を使う。
これまでに保存したプロジェクトファイルはそのまま読み込める。
"""
import io
import pickle

# 復元を許可する Python 組み込み型
_ALLOWED_BUILTINS = {
    "set", "frozenset", "slice", "complex", "range", "bytearray", "bytes",
    "list", "dict", "tuple", "int", "float", "str", "bool",
}

# 復元を許可する numpy の名前 (配列・dtype・スカラー値の復元に必要なものだけ)
_ALLOWED_NUMPY = {
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.numeric", "_frombuffer"),
}

# pandas が文字列データを pyarrow で持っている場合 (pandas 3 系 + pyarrow) の復元に必要な名前
_ALLOWED_PYARROW = {
    "_restore_array", "py_buffer", "type_for_alias", "chunked_array", "ChunkedArray",
}

# pandas の内部モジュールのうち、データの復元とは関係のない (コードの評価やファイル入出力を行う) もの
_BLOCKED_PANDAS_PREFIXES = (
    "pandas.io",
    "pandas.core.computation",
    "pandas.plotting",
    "pandas.util",
    "pandas.testing",
)


def _is_pandas_class(module, name):
    """pandas.DataFrame や pandas.arrays.StringArray のような、pandas が公開しているクラスかどうか"""
    if module not in ("pandas", "pandas.arrays"):
        return False
    try:
        import importlib
        obj = getattr(importlib.import_module(module), name, None)
    except Exception:
        return False
    return isinstance(obj, type)


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "__builtin__":  # 古い形式 (protocol 2) での builtins の別名
            module = "builtins"
        if module == "builtins" and name in _ALLOWED_BUILTINS:
            return super().find_class(module, name)
        if module == "collections" and name == "OrderedDict":
            return super().find_class(module, name)
        if module == "_codecs" and name == "encode":  # protocol 2 で bytes を復元するときに使われる
            return super().find_class(module, name)
        if module == "copyreg" and name == "_reconstructor":
            return super().find_class(module, name)
        if (module, name) in _ALLOWED_NUMPY:
            return super().find_class(module, name)
        if module.startswith("numpy.dtypes") and name.endswith("DType"):
            return super().find_class(module, name)
        if module == "pyarrow.lib" and name in _ALLOWED_PYARROW:
            return super().find_class(module, name)
        if _is_pandas_class(module, name):
            return super().find_class(module, name)
        if (module.startswith("pandas.core.") or module.startswith("pandas._libs.")) and \
                not module.startswith(_BLOCKED_PANDAS_PREFIXES):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"許可されていないデータ型が含まれています: {module}.{name}")


def safe_loads(data: bytes):
    """pickle.loads() の代わりに使う。許可されていない型が含まれていると UnpicklingError を出す。"""
    return _RestrictedUnpickler(io.BytesIO(data)).load()
