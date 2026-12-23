"""Export of the data a 2D plot shows, as CSV (issue #56).

No analysis logic here (see "Code conventions" in CONTRIBUTING.md): this module reads back what a
plot already shows. It runs over the registration of the plot export (`_plot_export`, issue
#27): every registered 2D plot gets "Export data…" next to "Export plot…" in its right-click
menu and at its export button; a 3D image does not (its profiles and proxigrams are 2D plots
of their own and do).

**What is exported:** the data of the plot's visible data items, in full, not just the zoomed
part (the shown ranges are in the metadata). Controls -- handles, hover rectangles, zoom bands,
guide lines, regions, texts -- and the items a view registered as hidden are left out.

- a curve (`PlotDataItem`) or standalone points (`ScatterPlotItem`): `x`, `y`; a histogram
  (`stepMode="center"`): `x_low`, `x_high`, `y`. The values as given to the item, not the log10
  pyqtgraph draws on a log axis.
- bars (`BarGraphItem`): `x` (or `x_low`, `x_high`), `y`.
- error bars (`ErrorBarItem`) go with the curve, points or bars they stand on (the same x and y):
  `error` where symmetric, else `error minus`, `error plus`.
- a map (`ImageItem` with one value per bin): long format `x_low`, `x_high`, `y_low`, `y_high`,
  `value`, in data units -- counts where the color scale is a logarithmic count scale (the image
  holds their log10, `ColorLevelsControl`) -- and `x_label`, `y_label` where an axis names its
  ticks (species). On such a count map a bin without an event is 0 (the image holds NaN there,
  log10(0) having no value); elsewhere a bin without a valid value (NaN: grayed out, too few ions,
  a denominator of 0) is an empty field. An RGBA overlay (the gray of empty cells) is not data.
- several series in one plot: one file in long format, the column `series` naming each by its
  legend name (or `annotate_export`'s), in the order drawn.

A view adds what the items do not say with `annotate_export` on an item: a series name where no
legend gives one, extra columns per point (e.g. `reliable`), or the true values of bars drawn
cut off at the top of the frame.

**Format:** UTF-8, comma-separated, a point as decimal separator, numbers at full precision
(`repr`), `true`/`false`, column names with their unit in brackets (from the axis labels). Above
the header the metadata of the plot export (`plot_metadata`: LIME, plot with the shown ranges,
dataset, range file, parameters) as comment lines starting with `#`, and a [Data] section naming
what x, y and value are and how many comment lines there are. No file beside it.
A second kind, "CSV for Excel (German locale)", is the same file -- metadata included -- with a
semicolon as separator, a decimal comma in the number fields and a UTF-8 byte order mark, which
Excel set to German needs to read numbers as numbers; the standard CSV stays the default.
`pandas.read_csv(path, comment="#")` reads the standard one; `numpy.genfromtxt(path, delimiter=",",
comments="#")` reads the numbers, and with `names=True, skip_header=<comment lines>` the names
too (genfromtxt takes the first line of a file as its header, even a comment).
"""

from __future__ import annotations

import csv
import io
import itertools
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyqtgraph as pg

from lime_apt.app._color_levels_common import LOG_COUNTS, ColorLevelsControl
from lime_apt.core.ion_names import plain_counts

DATA_ACTION_TEXT = "Export data…"

# The two kinds of file the data export writes (the file dialog's types).
CSV = "csv"
CSV_EXCEL_DE = "csv-excel-de"
FILE_TYPES = {CSV: "CSV (*.csv)", CSV_EXCEL_DE: "CSV for Excel (German locale) (*.csv)"}
# How each kind is written, for the line "format" of its metadata.
FORMAT_TEXTS = {
    CSV: "CSV (UTF-8, comma, point as decimal separator; empty field: no value)",
    CSV_EXCEL_DE: "CSV for Excel (German locale) (UTF-8 with byte order mark, semicolon, comma as decimal separator; empty field: no value)",
}

_EXPORT = "_lime_export"  # the attribute `annotate_export` sets on an item
_HTML_TAG = re.compile(r"<[^>]+>")
_UNIT_IN_PARENTHESES = re.compile(r"^(.*?)\s+\(([^()]*)\)\s*$")  # "Field (V/nm)", not "g(r)"
_UNIT_IN_BRACKETS = re.compile(r"^(.*?)\s+\[([^][\s]+)\]\s*$")  # "PME [%]", as the meta analysis writes it


def annotate_export(
    item, *, name: str | None = None, columns: dict | None = None, x=None, y=None, exclude: bool = False,
    y_name: str | None = None,
) -> None:
    """What the data export cannot read off `item` itself: the series `name` (where no legend
    names it), extra `columns` (name -> one value per point, or per bin of a map as a 2D array
    like the image), `x`, `y`, the true values where they differ from the drawn ones (bars drawn
    beside their position, cut off at the top of the frame, or a marker standing for a value),
    `exclude` for an item that is a hint, not data, and `y_name`, the name of the column of y (of a
    map: of its values) where "y" and the axis's unit do not say what it holds -- a fraction, which
    has no unit ("PME fraction", issue #142)."""
    item.__dict__[_EXPORT] = {
        "name": name, "columns": dict(columns or {}), "x": x, "y": y, "exclude": exclude, "y_name": y_name,
    }


def _annotation(item) -> dict:
    return item.__dict__.get(_EXPORT) or {
        "name": None, "columns": {}, "x": None, "y": None, "exclude": False, "y_name": None,
    }


# --- reading the plot ---------------------------------------------------------------------------


@dataclass
class Series:
    """One data item's data: `columns` (name -> 1D array), all of the same length."""

    name: str
    kind: str  # "curve", "histogram", "points", "bars", "map"
    columns: dict[str, np.ndarray] = field(default_factory=dict)
    x: np.ndarray | None = None  # what error bars are matched against (centers)
    y: np.ndarray | None = None  # the drawn y


@dataclass
class DataTable:
    """The table of a plot's data, kept by column: `blocks` are the series in the order drawn (each
    one's `columns` array per name, all of the same length), `columns` the names of the file's
    columns in order. A column a series lacks is empty in its rows."""

    columns: list[str]
    blocks: list[Series]
    axes: dict[str, str]  # "x", "y", "value" -> the axis or color bar label they come from

    @property
    def named(self) -> bool:
        """Whether the first column, `series`, names the series each row belongs to."""
        return bool(self.columns) and self.columns[0] == "series"

    @property
    def n_rows(self) -> int:
        return sum(_block_length(block) for block in self.blocks)

    @property
    def rows(self) -> list[list]:
        """The table cell by cell (a list per row, None for a missing value). Slow for a large map;
        the file is written from the columns (`format_csv`)."""
        rows = []
        for block in self.blocks:
            for k in range(_block_length(block)):
                row = []
                for key in self.columns:
                    if key == "series":
                        row.append(block.name)
                    elif key in block.columns:
                        row.append(block.columns[key][k])
                    else:
                        row.append(None)
                rows.append(row)
        return rows

    def column(self, name: str) -> list:
        index = self.columns.index(name)
        return [row[index] for row in self.rows]


def _block_length(block: Series) -> int:
    return len(next(iter(block.columns.values())))


def _plain_label(text) -> str:
    plain = _HTML_TAG.sub("", str(text or "")).replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").strip()
    return plain_counts(plain)  # a species the axis shows as `Sb₂Te₃` is `Sb2Te3` in the file (issue #100)


def _label_and_unit(axis: pg.AxisItem | None) -> tuple[str, str]:
    """An axis's label and unit: its `units`, else a unit in parentheses or brackets at the end of
    the label ("Field (V/nm)", "PME [%]") -- one word, or a percentage. "[z]" is not a unit."""
    if axis is None:
        return "", ""
    text = _plain_label(axis.labelText)
    units = _plain_label(axis.labelUnits)
    if units:
        return text, units
    match = _UNIT_IN_BRACKETS.match(text)
    if match and match.group(2) != "z":
        return text, match.group(2)
    match = _UNIT_IN_PARENTHESES.match(text)
    if match:
        inside = match.group(2).strip()
        if inside and " " not in inside:
            return text, inside
        if inside.startswith("%"):
            return text, "%"
    return text, ""


def column_name(name: str, unit: str) -> str:
    return f"{name} [{unit}]" if unit else name


def _tick_names(axis: pg.AxisItem | None) -> dict[float, str] | None:
    """The names an axis gives its ticks (`setTicks`, e.g. species), by position; None if it
    numbers them."""
    levels = getattr(axis, "_tickLevels", None) if axis is not None else None
    if not levels:
        return None
    names = {}
    for level in levels:
        for value, text in level:
            names[float(value)] = plain_counts(str(text))
    return names or None


def _visible(item) -> bool:
    return item.isVisible() and item.opacity() > 0


def _main_plot_item(entry) -> pg.PlotItem | None:
    """The first shown plot of `entry` that is not a color bar."""
    from lime_apt.app._plot_export import shown_plot_items

    for plot_item in shown_plot_items(entry.item):
        if not isinstance(plot_item, pg.ColorBarItem):
            return plot_item
    return None


def _image_values(entry, image_item: pg.ImageItem) -> tuple[np.ndarray, str, str]:
    """The values of a map in data units -- counts where its color bar is a logarithmic count
    scale (the image holds their log10, and NaN for a bin without an event: 0 here) -- and the
    label and unit of the value."""
    values = np.asarray(image_item.image, dtype=np.float64)
    owner = entry.owner
    controls = owner.findChildren(ColorLevelsControl) if owner is not None else []
    for control in controls:
        bar = control.color_bar()
        if any(ref() is image_item for ref in getattr(bar, "img_list", [])):
            label, unit = _label_and_unit(bar.getAxis("left"))
            if control.scale()[0] == LOG_COUNTS:
                with np.errstate(over="ignore", invalid="ignore"):
                    values = np.where(np.isfinite(values), np.round(10.0**values), 0.0)
                return values, label or "counts", unit or "counts"
            if label.split(" ")[0] == "count":  # a count map on a linear scale: the same column, 0 for no pair
                values = np.where(np.isfinite(values), values, 0.0)
            return values, label, unit
    for item in [entry.item, *_descendants(entry.item)]:
        if isinstance(item, pg.ColorBarItem) and any(ref() is image_item for ref in getattr(item, "img_list", [])):
            label, unit = _label_and_unit(item.getAxis("left"))
            return values, label, unit
    return values, "", ""


def _descendants(item) -> list:
    from lime_apt.app._plot_export import _descendants as descendants

    return descendants(item)


def _curve(item: pg.PlotDataItem, x_unit: str, y_name: str) -> Series | None:
    x, y = item.xData, item.yData  # as given, not the log10 drawn on a log axis
    if x is None or y is None or len(y) == 0:
        return None
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if item.opts.get("stepMode") in ("center", True) and x.size == y.size + 1:
        columns = {column_name("x_low", x_unit): x[:-1], column_name("x_high", x_unit): x[1:], y_name: y}
        return Series("", "histogram", columns, (x[:-1] + x[1:]) / 2, y)
    return Series("", "curve", {column_name("x", x_unit): x, y_name: y}, x, y)


def _points(item: pg.ScatterPlotItem, x_name: str, y_name: str) -> Series | None:
    x, y = item.getData()
    if x is None or len(x) == 0:
        return None
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return Series("", "points", {x_name: x, y_name: y}, x, y)


def _bars(item: pg.BarGraphItem, x_unit: str, y_name: str) -> Series | None:
    opts = item.opts

    def arr(key):
        value = opts.get(key)
        return None if value is None else np.asarray(value, dtype=np.float64)

    x, x0, x1, width = arr("x"), arr("x0"), arr("x1"), arr("width")
    height, y0, y1 = arr("height"), arr("y0"), arr("y1")
    if height is None and y1 is not None:
        height = y1 - (y0 if y0 is not None else 0.0)
    if height is None:
        return None
    n = np.atleast_1d(height).size
    if x is not None:
        x = np.broadcast_to(np.atleast_1d(x), (n,)).astype(np.float64)
        columns = {column_name("x", x_unit): x}
        centers = x
    elif x0 is not None and (x1 is not None or width is not None):
        x0 = np.broadcast_to(np.atleast_1d(x0), (n,)).astype(np.float64)
        x1 = x0 + np.broadcast_to(np.atleast_1d(width), (n,)) if x1 is None else np.broadcast_to(np.atleast_1d(x1), (n,))
        columns = {column_name("x_low", x_unit): x0, column_name("x_high", x_unit): np.asarray(x1, dtype=np.float64)}
        centers = (x0 + x1) / 2
    else:
        return None
    drawn = np.broadcast_to(np.atleast_1d(height), (n,)).astype(np.float64)
    if y0 is not None:
        drawn = drawn + np.broadcast_to(np.atleast_1d(y0), (n,))
    columns[y_name] = drawn
    return Series("", "bars", columns, centers, drawn)


def _map(entry, item: pg.ImageItem, axes: dict, x_unit: str, y_unit: str, bottom, left) -> Series | None:
    image = item.image
    if image is None or np.ndim(image) != 2:  # an RGBA overlay is not data
        return None
    values, label, unit = _image_values(entry, item)
    if pg.getConfigOption("imageAxisOrder") == "row-major":
        values = values.T  # always [x, y] below
    nx, ny = values.shape
    rect = item.mapRectToParent(item.boundingRect())
    x_edges = np.linspace(rect.left(), rect.right(), nx + 1)
    y_edges = np.linspace(rect.top(), rect.bottom(), ny + 1)
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    ix, iy = ix.ravel(), iy.ravel()
    columns = {
        column_name("x_low", x_unit): x_edges[ix],
        column_name("x_high", x_unit): x_edges[ix + 1],
        column_name("y_low", y_unit): y_edges[iy],
        column_name("y_high", y_unit): y_edges[iy + 1],
    }
    for axis, name, index, edges in ((bottom, "x_label", ix, x_edges), (left, "y_label", iy, y_edges)):
        names = _tick_names(axis)
        if names:
            centers = (edges[:-1] + edges[1:]) / 2
            columns[name] = np.array([names.get(float(round(c)), "") for c in centers[index]], dtype=object)
    columns[column_name("value", unit)] = values.ravel()
    axes["value"] = label
    return Series("", "map", columns)


def _error_columns(item: pg.ErrorBarItem, y_unit: str) -> tuple[np.ndarray, np.ndarray, dict] | None:
    opts = item.opts
    if opts.get("x") is None or opts.get("y") is None:
        return None
    x = np.atleast_1d(np.asarray(opts["x"], dtype=np.float64))
    y = np.atleast_1d(np.asarray(opts["y"], dtype=np.float64))

    def arr(key):
        value = opts.get(key)
        return None if value is None else np.broadcast_to(np.asarray(value, dtype=np.float64), x.shape)

    height, top, bottom = arr("height"), arr("top"), arr("bottom")
    if height is not None:
        return x, y, {column_name("error", y_unit): height / 2}
    if top is None and bottom is None:
        return None
    if top is not None and bottom is not None and np.array_equal(top, bottom, equal_nan=True):
        return x, y, {column_name("error", y_unit): top}
    out = {}
    if bottom is not None:
        out[column_name("error minus", y_unit)] = bottom
    if top is not None:
        out[column_name("error plus", y_unit)] = top
    return x, y, out


def plot_data(entry) -> DataTable:
    """The data of `entry`'s visible data items as one table (see the module docstring), or the
    table the view builds itself (`ExportablePlot.data`) where it gives one."""
    own = entry.data() if getattr(entry, "data", None) is not None else None
    if own is not None:
        return own
    plot_item = _main_plot_item(entry)
    if plot_item is None or entry.is_gl:
        raise ValueError("This plot has no data to export.")
    bottom, left = plot_item.getAxis("bottom"), plot_item.getAxis("left")
    x_label, x_unit = _label_and_unit(bottom)
    y_label, y_unit = _label_and_unit(left)
    axes = {"x": x_label, "y": y_label}
    x_name, y_name = column_name("x", x_unit), column_name("y", y_unit)
    hidden = {id(item) for item in entry.hidden_items()}
    series: list[Series] = []
    error_bars = []
    for item in plot_item.getViewBox().addedItems:
        if id(item) in hidden or not _visible(item) or _annotation(item)["exclude"]:
            continue
        found = None
        if isinstance(item, pg.PlotDataItem):
            found = _curve(item, x_unit, y_name)
            name = item.name()
        elif isinstance(item, pg.ScatterPlotItem):
            found = _points(item, x_name, y_name)
            name = item.name() if hasattr(item, "name") else None
        elif isinstance(item, pg.BarGraphItem):
            found = _bars(item, x_unit, y_name)
            name = item.name() if hasattr(item, "name") else None
        elif isinstance(item, pg.ImageItem):
            found = _map(entry, item, axes, x_unit, y_unit, bottom, left)
            name = None
        elif isinstance(item, pg.ErrorBarItem):
            error_bars.append(item)
            continue
        if found is None:
            continue
        note = _annotation(item)
        found.name = note["name"] or name or ""
        if note["y"] is not None and found.kind != "map":
            found.columns[y_name] = np.asarray(note["y"], dtype=np.float64)
        if note["x"] is not None and x_name in found.columns:
            found.columns[x_name] = np.asarray(note["x"], dtype=np.float64)
        if note["y_name"] is not None:
            drawn_name = next(reversed(found.columns)) if found.kind == "map" else y_name
            found.columns = {note["y_name"] if key == drawn_name else key: value for key, value in found.columns.items()}
        for key, value in note["columns"].items():
            found.columns[key] = np.asarray(value).ravel() if found.kind == "map" else np.asarray(value)
        series.append(found)
    for item in error_bars:
        columns = _error_columns(item, y_unit)
        if columns is None:
            continue
        ex, ey, errors = columns
        target = next(
            (
                s for s in series
                if s.x is not None and s.x.size == ex.size and np.allclose(s.x, ex, equal_nan=True)
                and np.allclose(s.y, ey, equal_nan=True)
            ),
            None,
        )  # fmt: skip
        if target is None:
            note = _annotation(item)
            target = Series(note["name"] or "error bars", "points", {x_name: ex, y_name: ey}, ex, ey)
            series.append(target)
        target.columns.update(errors)
    if not series:
        raise ValueError("The plot shows no data.")
    return table_of(series, axes)


def table_of(series: list[Series], axes: dict[str, str]) -> DataTable:
    """The table of `series` (at least one): with the column `series` where there are several,
    unnamed ones numbered; then the columns of all of them in order of first appearance."""
    named = len(series) > 1
    if named:
        unnamed = 0
        for s in series:
            if not s.name:
                unnamed += 1
                s.name = f"series {unnamed}"
    columns: list[str] = ["series"] if named else []
    for s in series:
        for key in s.columns:
            if key not in columns:
                columns.append(key)
    return DataTable(columns, series, axes)


# --- writing ------------------------------------------------------------------------------------


_DECIMAL_POINT = re.compile(r"(?<=\d)\.(?=\d)")


def with_decimal_comma(text: str) -> str:
    """`text` with a decimal comma for every decimal point between two digits: what "CSV for Excel
    (German locale)" writes for a number, and "Copy for Excel (German)" of a table (`_table_copy`)
    for the numbers in a cell's text. A point elsewhere (an abbreviation, "m/n.") stays."""
    return _DECIMAL_POINT.sub(",", text)


def _cell(value, decimal_comma: bool = False) -> str:
    """One field: full precision (`repr`), `true`/`false`, empty for missing and NaN; a number
    with a decimal comma if `decimal_comma`."""
    text = _plain_cell(value)
    if decimal_comma and isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
        text = with_decimal_comma(text)
    return text


def _plain_cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if not math.isfinite(value):
            return ""
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return repr(value)
    return str(value)


def _comment_lines(meta: dict, format_parameters_text, heading: str = "LIME plot data") -> list[str]:
    text = format_parameters_text(meta).replace("# LIME plot parameters", heading, 1)
    return [f"# {line}" if line else "#" for line in text.splitlines()]


def data_metadata(entry, table: DataTable, kind: str = CSV) -> dict[str, dict]:
    """The metadata of the plot export (`plot_metadata`), with a [Data] section instead of the
    figure's [Export]: how the file of `kind` is written and what the columns are."""
    from lime_apt.app._plot_export import ExportSettings, plot_metadata

    meta = plot_metadata(entry, ExportSettings())
    meta.pop("Export", None)
    data = {"format": FORMAT_TEXTS[kind], "rows": table.n_rows}
    for key in ("x", "y", "value"):
        if table.axes.get(key):
            data[key] = table.axes[key]
    data["content"] = "the full data of the plot's visible data items, not only the shown range (in [Plot])"
    data["comment lines"] = 0  # filled in by `format_csv`: the lines before the header
    meta["Data"] = data
    return meta


_FIELD_WRITERS: dict = {}  # delimiter -> (buffer, csv.writer) of `_csv_field`


def _csv_field(text: str, delimiter: str) -> str:
    """`text` as `csv.writer` writes it as a field (quoted where it holds the separator, a quote
    or a line break)."""
    if text == "":
        return ""
    if not any(c in text for c in (delimiter, '"', "\n", "\r")):
        return text
    if delimiter not in _FIELD_WRITERS:
        buffer = io.StringIO()
        _FIELD_WRITERS[delimiter] = (buffer, csv.writer(buffer, delimiter=delimiter, lineterminator=""))
    buffer, writer = _FIELD_WRITERS[delimiter]
    buffer.seek(0)
    buffer.truncate()
    writer.writerow([text])
    return buffer.getvalue()


def _float_texts(values: np.ndarray, decimal_comma: bool) -> list[str]:
    """`_plain_cell` of every float: an integer below 1e15 as an integer, anything else `repr`
    (once per distinct value), empty for NaN and infinity."""
    values = values.astype(np.float64, copy=False)
    out = np.full(values.shape, "", dtype=object)
    finite = np.isfinite(values)
    whole = finite & (np.abs(values) < 1e15) & (values == np.floor(values))
    out[whole] = values[whole].astype(np.int64).astype(str).astype(object)
    rest = finite & ~whole
    if rest.any():
        distinct, inverse = np.unique(values[rest], return_inverse=True)
        texts = [repr(v) for v in distinct.tolist()]
        if decimal_comma:
            texts = [with_decimal_comma(t) for t in texts]
        out[rest] = np.array(texts, dtype=object)[inverse.ravel()]
    return out.tolist()


def _column_texts(values: np.ndarray, delimiter: str, decimal_comma: bool) -> list[str]:
    """The fields of one column, as `_cell` and `csv.writer` would write them one by one."""
    values = np.asarray(values)
    kind = values.dtype.kind
    if kind == "b":
        return np.where(values, "true", "false").tolist()
    if kind in "iu":
        return values.astype(str).tolist()
    if kind == "f":
        return _float_texts(values, decimal_comma)
    cache: dict = {}
    out = []
    for value in values.tolist():
        if isinstance(value, str) and value in cache:
            out.append(cache[value])
            continue
        text = _csv_field(_cell(value, decimal_comma), delimiter)
        if isinstance(value, str):
            cache[value] = text
        out.append(text)
    return out


def _body_lines(table: DataTable, delimiter: str, decimal_comma: bool) -> str:
    """The rows, one line each, built column by column and joined once."""
    template = delimiter.join(["%s"] * len(table.columns))
    parts = []
    for block in table.blocks:
        n = _block_length(block)
        fields = []
        for key in table.columns:
            if key == "series":
                fields.append(itertools.repeat(_csv_field(block.name, delimiter)))
            elif key in block.columns:
                column = np.asarray(block.columns[key])
                if len(column) < n:
                    raise ValueError(f"column {key!r} has {len(column)} values for {n} rows")
                fields.append(_column_texts(column[:n], delimiter, decimal_comma))
            else:
                fields.append(itertools.repeat(""))
        parts.append("\n".join(map(template.__mod__, zip(*fields, strict=False))))
    return "\n".join(parts)


def format_csv(entry, table: DataTable, kind: str = CSV) -> str:
    """The file's text: `CSV`, or `CSV_EXCEL_DE` (semicolon, decimal comma; the byte order mark
    is added when it is written). Built column by column (NumPy) and joined once: the Saxey map's
    10^6 rows took 2.4 s (3.2 s for the German variant) cell by cell (issue #89)."""
    from lime_apt.app._plot_export import format_parameters_text

    meta = data_metadata(entry, table, kind)
    lines = _comment_lines(meta, format_parameters_text)
    # numpy's genfromtxt(names=True) takes the first line of the file as the header, comment or
    # not; with `skip_header` set to this number it finds the real one.
    meta["Data"]["comment lines"] = len(lines)
    lines = _comment_lines(meta, format_parameters_text)
    excel = kind == CSV_EXCEL_DE
    delimiter = ";" if excel else ","
    header = io.StringIO()
    csv.writer(header, delimiter=delimiter, lineterminator="\n").writerow(table.columns)
    body = _body_lines(table, delimiter, excel)
    return "\n".join(lines) + "\n" + header.getvalue() + body + ("\n" if body else "")


def export_data(entry, path: str | Path, kind: str = CSV) -> Path:
    """Write `entry`'s data to `path` (extension .csv) as `kind` (`CSV`, `CSV_EXCEL_DE`); returns
    the file written."""
    if kind not in FILE_TYPES:
        raise ValueError(f"unknown kind of file: {kind}")
    reason = entry.busy_reason()
    if reason is not None:
        raise RuntimeError(reason)
    path = Path(path).with_suffix(".csv")
    table = plot_data(entry)
    encoding = "utf-8-sig" if kind == CSV_EXCEL_DE else "utf-8"  # Excel needs the BOM to read UTF-8
    path.write_text(format_csv(entry, table, kind), encoding=encoding, newline="")
    return path


# --- tables (issue #109) -------------------------------------------------------------------------

TABLE_ACTION_TEXT = "Export table…"


def table_metadata(owner, title: str, n_rows: int, parameters: dict, kind: str = CSV) -> dict[str, dict]:
    """The metadata of a table's export: as for a plot's data (`data_metadata`), with a [Table]
    section (its title and view) instead of [Plot]."""
    from lime_apt.app._plot_export import _plain, source_sections

    lime, dataset_section, range_section = source_sections(owner)
    table = {"title": title, "view": getattr(owner, "EXPORT_VIEW_TITLE", type(owner).__name__)}
    data = {
        "format": FORMAT_TEXTS[kind],
        "rows": n_rows,
        "content": "the full table, one row per line as shown, in the order of its numbers",
        "comment lines": 0,  # filled in by `format_table_csv`
    }
    return _plain({"LIME": lime, "Table": table, "Dataset": dataset_section, "Range file": range_section,
                   "Parameters": parameters, "Data": data})  # fmt: skip


def format_table_csv(owner, title: str, columns: dict, parameters: dict, kind: str = CSV) -> str:
    """The text of a table's CSV: `columns` (name -> one value per row, all of the same length),
    with the metadata (`table_metadata`) as `#` lines above the header, written as the data export
    writes a plot's data (`format_csv`): `CSV`, or `CSV_EXCEL_DE`."""
    from lime_apt.app._plot_export import format_parameters_text

    arrays = {name: np.asarray(values) for name, values in columns.items()}
    lengths = {len(values) for values in arrays.values()}
    if len(lengths) > 1:
        raise ValueError(f"the columns of a table must have one length, not {sorted(lengths)}")
    table = table_of([Series("", "table", arrays)], {})
    meta = table_metadata(owner, title, table.n_rows if arrays else 0, parameters, kind)
    heading = "LIME table data"
    lines = _comment_lines(meta, format_parameters_text, heading)
    meta["Data"]["comment lines"] = len(lines)
    lines = _comment_lines(meta, format_parameters_text, heading)
    excel = kind == CSV_EXCEL_DE
    delimiter = ";" if excel else ","
    header = io.StringIO()
    newline = chr(10)
    csv.writer(header, delimiter=delimiter, lineterminator=newline).writerow(table.columns)
    body = _body_lines(table, delimiter, excel) if arrays and table.n_rows else ""
    return newline.join(lines) + newline + header.getvalue() + body + (newline if body else "")


def export_table(owner, title: str, columns: dict, parameters: dict, path: str | Path, kind: str = CSV) -> Path:
    """Write a table (`format_table_csv`) to `path` (extension .csv) as `kind`; returns the file.
    Refused (RuntimeError) for a table that holds no result of `owner`'s dataset (issue #137)."""
    from lime_apt.app._shown_result import export_refusal

    if kind not in FILE_TYPES:
        raise ValueError(f"unknown kind of file: {kind}")
    refusal = export_refusal(owner)
    if refusal is not None:
        raise RuntimeError(refusal)
    path = Path(path).with_suffix(".csv")
    text = format_table_csv(owner, title, columns, parameters, kind)
    encoding = "utf-8-sig" if kind == CSV_EXCEL_DE else "utf-8"  # Excel needs the BOM to read UTF-8
    path.write_text(text, encoding=encoding, newline="")
    return path
