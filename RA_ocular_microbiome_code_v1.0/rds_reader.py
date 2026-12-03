"""Reader for the gzip/XDR RDS representation of the released APRAC metadata tibble."""

import gzip
import struct
from typing import Any

import numpy as np
import pandas as pd


NA_INT = -2147483648


class RDSParser:
    """Small reader for the RDS subset used by this public metadata tibble."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def read_int(self) -> int:
        value = struct.unpack_from(">i", self.data, self.pos)[0]
        self.pos += 4
        return value

    def read_ints(self, count: int) -> list[int]:
        values = struct.unpack_from(f">{count}i", self.data, self.pos)
        self.pos += 4 * count
        return list(values)

    def read_doubles(self, count: int) -> list[float]:
        values = struct.unpack_from(f">{count}d", self.data, self.pos)
        self.pos += 8 * count
        return list(values)

    def read_header(self) -> dict[str, Any]:
        magic = self.data[:2].decode(errors="replace")
        self.pos = 2
        versions = [self.read_int() for _ in range(3)]
        encoding_length = self.read_int()
        encoding = self.data[self.pos : self.pos + encoding_length].decode(
            "utf-8", errors="replace"
        )
        self.pos += encoding_length
        return {"magic": magic, "versions": versions, "encoding": encoding}

    def parse(self) -> dict[str, Any]:
        info = self.read_int()
        if info == 254:
            return {"rtype": "NULL", "values": None}
        sexptype = info & 255
        has_attributes = bool(info & 512)
        has_tag = bool(info & 1024)

        if sexptype == 0:
            return {"rtype": "NULL", "values": None}
        if sexptype == 1:
            return {"rtype": "symbol", "values": scalar_value(self.parse())}
        if sexptype == 2:
            if has_attributes:
                self.parse()
            tag = scalar_value(self.parse()) if has_tag else None
            car = self.parse()
            cdr = self.parse()
            values: dict[str, Any] = {}
            if tag is not None:
                values[str(tag)] = car
            if isinstance(cdr, dict) and cdr.get("rtype") == "pairlist":
                values.update(cdr["values"])
            return {"rtype": "pairlist", "values": values}
        if sexptype == 9:
            length = self.read_int()
            if length == -1:
                return {"rtype": "char", "values": None}
            raw = self.data[self.pos : self.pos + length]
            self.pos += length
            return {"rtype": "char", "values": raw.decode("utf-8", errors="replace")}
        if sexptype in (10, 13):
            count = self.read_int()
            obj = {
                "rtype": "logical" if sexptype == 10 else "integer",
                "values": self.read_ints(count),
            }
            if has_attributes:
                obj["attrs"] = attributes_dict(self.parse())
            return obj
        if sexptype == 14:
            count = self.read_int()
            obj = {"rtype": "real", "values": self.read_doubles(count)}
            if has_attributes:
                obj["attrs"] = attributes_dict(self.parse())
            return obj
        if sexptype == 16:
            count = self.read_int()
            obj = {"rtype": "string", "values": [scalar_value(self.parse()) for _ in range(count)]}
            if has_attributes:
                obj["attrs"] = attributes_dict(self.parse())
            return obj
        if sexptype == 19:
            count = self.read_int()
            obj = {"rtype": "vector", "values": [self.parse() for _ in range(count)]}
            if has_attributes:
                obj["attrs"] = attributes_dict(self.parse())
            return obj

        raise ValueError(
            f"Unsupported R SEXPTYPE {sexptype} at offset {self.pos - 4}; info={info}"
        )


def scalar_value(obj: Any) -> Any:
    if not isinstance(obj, dict):
        return obj
    return obj.get("values")


def attributes_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict) and obj.get("rtype") == "pairlist":
        return obj["values"]
    if isinstance(obj, dict) and obj.get("rtype") == "NULL":
        return {}
    return obj or {}


def column_values(column: dict[str, Any]) -> list[Any]:
    values = column["values"]
    attrs = column.get("attrs") or {}
    classes = scalar_value(attrs.get("class")) if attrs.get("class") else None
    if isinstance(classes, str):
        classes = [classes]

    if classes and "factor" in classes:
        levels = scalar_value(attrs.get("levels")) if attrs.get("levels") else []
        return [levels[value - 1] if 1 <= value <= len(levels) else np.nan for value in values]
    if column["rtype"] in {"integer", "logical"}:
        return [np.nan if value == NA_INT else value for value in values]
    return values


def read_metadata_rds(path):
    """Read the released sample metadata with its factor labels and missing values."""
    with gzip.open(path, "rb") as stream:
        parser = RDSParser(stream.read())
    if parser.read_header()["magic"] != "X\n":
        raise ValueError("Expected an XDR-serialized R metadata object")
    obj = parser.parse()
    names = scalar_value(obj["attrs"]["names"])
    if len(names) != len(set(names)) or len(names) != len(obj["values"]):
        raise ValueError("Duplicate or malformed metadata column names")
    return pd.DataFrame({name: column_values(column) for name, column in zip(names, obj["values"])})
