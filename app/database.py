"""SQLite persistence for local projects. Media files remain on disk."""
from contextlib import contextmanager
import json
import logging
import re
import sqlite3
import time
from pathlib import Path
from app.models import VideoJob

from app.source_cache import youtube_id

SCHEMA_VERSION = 2

class Store:
    def __init__(self, jobs_dir):
        self.legacy = Path(jobs_dir)
        self.path = self.legacy.parent / 'clipforge.sqlite3'

    @contextmanager
    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            db.execute('PRAGMA foreign_keys=ON')
            db.execute('PRAGMA journal_mode=WAL')
            version = db.execute('PRAGMA user_version').fetchone()[0]
            if version > SCHEMA_VERSION:
                raise RuntimeError('Database created by a newer ClipForge version')
            if version == 0:
                db.executescript('''BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS videos (
                    id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL, channel TEXT NOT NULL, duration REAL NOT NULL,
                    thumbnail TEXT NOT NULL, source_url TEXT NOT NULL, created_at REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY, name TEXT, video_id INTEGER REFERENCES videos(id),
                    status TEXT NOT NULL, progress INTEGER NOT NULL,
                    created_at REAL NOT NULL, updated_at REAL NOT NULL, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS clips (
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    id TEXT NOT NULL, position INTEGER NOT NULL, status TEXT NOT NULL,
                    render_status TEXT NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY(project_id,id));
                CREATE TABLE IF NOT EXISTS transcripts (
                    project_id TEXT PRIMARY KEY REFERENCES projects(id) ON DELETE CASCADE,
                    payload TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS projects_updated ON projects(updated_at DESC);
                CREATE INDEX IF NOT EXISTS projects_video ON projects(video_id);
                PRAGMA user_version=1; COMMIT;''')
            if version < 2:
                db.executescript("""BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS youtube_cache (
                    youtube_id TEXT NOT NULL, resolution INTEGER NOT NULL,
                    video_id INTEGER NOT NULL REFERENCES videos(id),
                    size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL,
                    PRIMARY KEY(youtube_id,resolution,video_id));
                CREATE TABLE IF NOT EXISTS deleted_projects (id TEXT PRIMARY KEY);
                COMMIT;""")
                with db:
                    for row in db.execute('SELECT video_id,payload FROM projects WHERE video_id IS NOT NULL').fetchall():
                        try: self._index_source(db,VideoJob.model_validate_json(row['payload']),row['video_id'])
                        except (ValueError,OSError): pass
                    db.execute('PRAGMA user_version=2')
            with db:
                yield db
        finally:
            db.close()

    def _write(self, db, job, stamp=None):
        now = time.time() if stamp is None else stamp
        vid = None
        if job.video_path and job.authorized:
            path = str(Path(job.video_path).resolve())
            db.execute('''INSERT INTO videos(path,title,channel,duration,thumbnail,source_url,created_at)
                VALUES(?,?,?,?,?,?,?) ON CONFLICT(path) DO NOTHING''',
                (path,job.title,job.channel,job.duration,job.thumbnail,job.url,now))
            vid = db.execute('SELECT id FROM videos WHERE path=?',(path,)).fetchone()[0]
        if vid is not None: self._index_source(db,job,vid)
        data = job.model_dump(mode='json', exclude={'clips'})
        db.execute('''INSERT INTO projects(id,video_id,status,progress,created_at,updated_at,payload)
            VALUES(?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET video_id=excluded.video_id,
            status=excluded.status, progress=excluded.progress, updated_at=excluded.updated_at,
            payload=excluded.payload''',(job.job_id,vid,job.status,job.progress,now,now,json.dumps(data,ensure_ascii=False)))
        db.execute('DELETE FROM clips WHERE project_id=?',(job.job_id,))
        db.executemany('INSERT INTO clips VALUES(?,?,?,?,?,?)',[(job.job_id,c.id,i,c.status.value,c.render_status,c.model_dump_json()) for i,c in enumerate(job.clips)])

    def _index_source(self,db,job,vid):
        key=youtube_id(job.url)
        # Index only successful, identified URL imports; never infer identity from filenames.
        if not key or key!=job.video_id or not job.authorized or not job.source_resolution or not job.video_path or not 2<=job.duration<=14400: return
        path=Path(job.video_path)
        try:
            stat=path.stat()
            if not path.is_file() or stat.st_size<=0: return
        except OSError: return
        db.execute('INSERT OR IGNORE INTO youtube_cache VALUES(?,?,?,?,?)',(key,job.source_resolution,vid,stat.st_size,stat.st_mtime_ns))

    def cached_youtube(self,key,resolution):
        with self.connect() as db:
            rows=db.execute("""SELECT v.*,c.resolution,c.size,c.mtime_ns FROM youtube_cache c
                JOIN videos v ON v.id=c.video_id WHERE c.youtube_id=? AND c.resolution<=?
                ORDER BY c.resolution DESC,v.created_at DESC""",(key,resolution)).fetchall()
            for row in rows:
                path=Path(row['path'])
                try:
                    stat=path.stat()
                    if path.is_file() and stat.st_size==row['size'] and stat.st_mtime_ns==row['mtime_ns']:
                        return dict(row)
                except OSError: pass
        return None

    def delete(self,jid):
        with self.connect() as db:
            db.execute('INSERT OR IGNORE INTO deleted_projects VALUES(?)',(jid,))
            db.execute('DELETE FROM projects WHERE id=?',(jid,))

    def save(self, job):
        with self.connect() as db: self._write(db,job)

    def migrate(self):
        """Import each legacy job once; keep original files untouched for recovery."""
        with self.connect() as db:
            existing = {r[0] for r in db.execute('SELECT id FROM projects UNION SELECT id FROM deleted_projects')}
            for path in self.legacy.glob('*.json'):
                if path.stem in existing: continue
                db.execute("SAVEPOINT legacy_job")
                try:
                    job = VideoJob.model_validate_json(path.read_text(encoding='utf-8'))
                    if job.job_id != path.stem or not re.fullmatch(r'[a-f0-9]{8,32}',job.job_id):
                        raise ValueError('Invalid legacy job ID')
                    transcript = None
                    if path.with_suffix('.transcript').is_file():
                        try:
                            transcript = json.loads(path.with_suffix('.transcript').read_text(encoding='utf-8'))
                            if not isinstance(transcript,list): raise ValueError('Transcript is not a list')
                        except (ValueError,OSError) as exc:
                            logging.getLogger(__name__).warning('Legacy transcript %s not imported: %s',path.name,exc)
                            transcript = None
                    self._write(db,job,path.stat().st_mtime)
                    if transcript is not None:
                        db.execute('INSERT INTO transcripts VALUES(?,?)',(job.job_id,json.dumps(transcript,ensure_ascii=False)))
                except (ValueError,OSError,sqlite3.IntegrityError) as exc:
                    db.execute("ROLLBACK TO legacy_job")
                    logging.getLogger(__name__).warning('Legacy project %s not imported: %s',path.name,exc)
                finally:
                    db.execute('RELEASE legacy_job')

    def load(self, jid):
        with self.connect() as db:
            db.execute('BEGIN')
            row = db.execute('SELECT payload FROM projects WHERE id=?',(jid,)).fetchone()
            if row is None: return None
            data = json.loads(row[0])
            data['clips'] = [json.loads(r[0]) for r in db.execute('SELECT payload FROM clips WHERE project_id=? ORDER BY position',(jid,))]
            return VideoJob.model_validate(data)

    def ids(self):
        with self.connect() as db:
            return [r[0] for r in db.execute('SELECT id FROM projects ORDER BY updated_at DESC,id')]

    def save_transcript(self,jid,segments):
        with self.connect() as db:
            db.execute('INSERT INTO transcripts VALUES(?,?) ON CONFLICT(project_id) DO UPDATE SET payload=excluded.payload',(jid,json.dumps(segments,ensure_ascii=False)))

    def transcript(self,jid):
        with self.connect() as db:
            row = db.execute('SELECT payload FROM transcripts WHERE project_id=?',(jid,)).fetchone()
            return json.loads(row[0]) if row else None

    def projects(self):
        with self.connect() as db:
            rows = db.execute('''SELECT p.id AS job_id,p.name,p.status,p.progress,p.created_at,p.updated_at,p.payload,
                v.id AS library_id,v.path,COUNT(c.id) AS clip_count,
                SUM(CASE WHEN c.status='accepted' THEN 1 ELSE 0 END) AS accepted_count,
                SUM(CASE WHEN c.render_status='done' THEN 1 ELSE 0 END) AS exported_count
                FROM projects p LEFT JOIN videos v ON v.id=p.video_id LEFT JOIN clips c ON c.project_id=p.id
                GROUP BY p.id ORDER BY p.updated_at DESC,p.id''').fetchall()
        result=[]
        for row in rows:
            item=dict(row); data=json.loads(item.pop('payload')); path=item.pop('path')
            item.update(title=data['title'],name=item['name'] or data['title'],duration=data['duration'],message=data['message'],source_available=bool(path and Path(path).is_file()))
            result.append(item)
        return result

    def rename(self,jid,name):
        with self.connect() as db:
            db.execute('UPDATE projects SET name=?,updated_at=? WHERE id=?',(name,time.time(),jid))

    def videos(self):
        with self.connect() as db:
            rows=db.execute('''SELECT v.*,COUNT(p.id) AS project_count FROM videos v LEFT JOIN projects p ON p.video_id=v.id GROUP BY v.id ORDER BY v.created_at DESC,v.id DESC''').fetchall()
        result=[]
        for row in rows:
            item=dict(row); path=Path(item.pop('path')); item['available']=path.is_file()
            result.append(item)
        return result

    def video(self,vid):
        with self.connect() as db:
            row=db.execute('SELECT * FROM videos WHERE id=?',(vid,)).fetchone()
            return dict(row) if row else None
