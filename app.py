"""Локальный каталог лесополос. Один процесс обслуживает очередь снимков."""

import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    func,
    select,
)

from analysis import analyze, load_model

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024**2
root = Path(app.instance_path)
root.mkdir(exist_ok=True)
db = create_engine(os.getenv("DATABASE_URL", f"sqlite:///{root}/forest.db"))
schema = MetaData()
strips = Table(
    "forest_strips",
    schema,
    Column("id", Integer, primary_key=True),
    Column("quality", String(20), nullable=False),
    *(
        Column(k, Float, nullable=False)
        for k in ("area_m2", "length_m", "width_m", "density", "ndvi", "lat", "lon")
    ),
    *(Column(k, String(500)) for k in ("default_img", "mask_img", "ndvi_img")),
    Column("created_at", DateTime, server_default=func.now()),
)
schema.create_all(db)
queue = ThreadPoolExecutor(max_workers=1)
tasks = {}
qualities = {
    "Good": "Хорошее",
    "Satisfactory": "Удовлетворительное",
    "Poor": "Слабое",
    "Dry / Dead": "Низкий NDVI",
}
app.jinja_env.globals.update(qualities=qualities)


@lru_cache(maxsize=1)
def model():
    return load_model(os.getenv("MODEL_PATH", "best_unet.pth"))


def process(files, task):
    records = done = 0
    for index, path in enumerate(files, 1):
        task.update(
            status="processing",
            progress=int(100 * (index - 1) / len(files)),
            message=f"Анализ снимка {index} из {len(files)}",
        )
        try:
            items = analyze(path, model(), path.parent)
            with db.begin() as conn:
                for item in items:
                    prefix = f"{path.parent.name}/{item['id']}"
                    conn.execute(
                        strips.insert().values(
                            **{
                                k: float(item[k])
                                for k in ("area_m2", "length_m", "width_m", "density")
                            },
                            quality=item["quality"],
                            ndvi=item["mean_ndvi"],
                            lat=item["centroid_lat"],
                            lon=item["centroid_lon"],
                            default_img=prefix + "-rgb.png",
                            mask_img=prefix + "-mask.png",
                            ndvi_img=prefix + "-ndvi.png",
                        )
                    )
            records += len(items)
            done += 1
            path.unlink(missing_ok=True)
        except Exception as error:
            app.logger.exception("Ошибка обработки снимка")
            shutil.rmtree(path.parent, ignore_errors=True)
            task["message"] = (
                str(error)
                if isinstance(error, ValueError)
                else "Проверьте формат снимка и файл весов"
            )
    task.update(
        status="completed" if done == len(files) else "partial" if done else "error",
        records=records,
        done=done,
    )


@app.post("/upload")
def upload():
    files = request.files.getlist("files")
    if not files or any(
        not f.filename.lower().endswith((".tif", ".tiff")) for f in files
    ):
        return jsonify(success=False, error="Выберите файлы GeoTIFF"), 400
    paths = []
    try:
        for file in files:
            path = root / uuid4().hex / "input.tif"
            path.parent.mkdir()
            paths.append(path)
            file.save(path)
        key = uuid4().hex
        tasks[key] = {"status": "queued", "total": len(paths), "message": "В очереди"}
        queue.submit(process, paths, tasks[key])
    except Exception:
        for path in paths:
            shutil.rmtree(path.parent, ignore_errors=True)
        raise
    return jsonify(success=True, task_id=key, file_count=len(paths))


@app.get("/task-status/<key>")
def status(key):
    return jsonify(tasks.get(key, {"status": "error", "message": "Задача не найдена"}))


@app.get("/api/image/<uid>/<filename>")
def image(uid, filename):
    if (
        len(uid) != 32
        or not all(c in "0123456789abcdef" for c in uid)
        or not filename.endswith(".png")
    ):
        abort(404)
    return send_from_directory(root / uid, filename)


@app.get("/strip/<int:strip_id>")
@app.get("/api/strips/<int:strip_id>")
def detail(strip_id):
    with db.connect() as conn:
        row = (
            conn.execute(select(strips).where(strips.c.id == strip_id))
            .mappings()
            .first()
        )
    if row is None:
        abort(404)
    if request.path.startswith("/api/"):
        return jsonify(dict(row))
    return render_template("detail.html", strip=row)


@app.get("/api/stats")
def stats():
    with db.connect() as conn:
        row = (
            conn.execute(
                select(
                    func.count().label("total_strips"),
                    func.sum(strips.c.area_m2).label("total_area"),
                    func.avg(strips.c.ndvi).label("avg_ndvi"),
                ).select_from(strips)
            )
            .mappings()
            .one()
        )
    return jsonify(success=True, data=dict(row))


@app.get("/")
@app.get("/api/strips")
def index():
    query = select(strips)
    args = request.args
    if args.get("quality"):
        query = query.where(strips.c.quality == args["quality"])
    for name, column in [("ndvi", strips.c.ndvi), ("area", strips.c.area_m2)]:
        for suffix, compare in [("min", column.__ge__), ("max", column.__le__)]:
            value = args.get(f"{name}_{suffix}", type=float)
            if value is not None:
                query = query.where(compare(value))
    if args.get("search_id"):
        query = query.where(strips.c.id == args.get("search_id", type=int))
    sort = strips.c.get(args.get("sort_by", "id"), strips.c.id)
    order = (
        sort.asc() if args.get("sort_order", "DESC").upper() == "ASC" else sort.desc()
    )
    with db.connect() as conn:
        rows = conn.execute(query.order_by(order)).mappings().all()
    if request.path.startswith("/api/"):
        return jsonify(success=True, count=len(rows), data=[dict(row) for row in rows])
    return render_template("index.html", rows=rows)
