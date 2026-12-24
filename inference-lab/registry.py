"""Append-only registry of model versions, validations, datasets and releases.

Metadata lives in SQLite. Contents live in files named by their SHA-256. Everything
sits under models/registry, relative to the working directory like the other data
folders. See docs/BIL-003.md for the reasoning behind the rules.
"""
import contextlib,datetime,hashlib,json,logging,os,sqlite3,tempfile
from pathlib import Path

seeds={'torch':'base.pt','tree':'tree.ubj','onnx':'base.onnx','fused':'optimized.onnx','int8':'static.onnx'}
# Only valid against one specific PyTorch version
derived={'onnx','fused','int8'}
schema='''
CREATE TABLE versions(id INTEGER PRIMARY KEY,model TEXT NOT NULL,version INTEGER NOT NULL,sha256 TEXT NOT NULL,bytes INTEGER NOT NULL,origin TEXT NOT NULL,experiment TEXT,created TEXT NOT NULL,detail TEXT NOT NULL,UNIQUE(model,version),UNIQUE(model,sha256));
CREATE TABLE validations(id INTEGER PRIMARY KEY,version_id INTEGER NOT NULL REFERENCES versions(id),reference TEXT,preprocessing TEXT NOT NULL,passed INTEGER NOT NULL,experiment TEXT,created TEXT NOT NULL,detail TEXT NOT NULL);
CREATE TABLE datasets(id INTEGER PRIMARY KEY,name TEXT NOT NULL,version INTEGER NOT NULL,sha256 TEXT NOT NULL,bytes INTEGER NOT NULL,created TEXT NOT NULL,detail TEXT NOT NULL,UNIQUE(name,version),UNIQUE(name,sha256));
CREATE TABLE releases(id INTEGER PRIMARY KEY,action TEXT NOT NULL,source INTEGER REFERENCES releases(id),note TEXT NOT NULL,created TEXT NOT NULL);
CREATE TABLE members(release_id INTEGER NOT NULL REFERENCES releases(id),version_id INTEGER NOT NULL REFERENCES versions(id),PRIMARY KEY(release_id,version_id));
'''
# Models trained by studies. No release can contain them, so they are not versions
candidates='CREATE TABLE candidates(id INTEGER PRIMARY KEY,experiment TEXT NOT NULL,name TEXT NOT NULL,family TEXT NOT NULL,sha256 TEXT NOT NULL,created TEXT NOT NULL,detail TEXT NOT NULL,UNIQUE(experiment,name))'
tables=('versions','validations','datasets','releases','members')

class IntegrityError(RuntimeError):
    """Stored content is missing or does not match its SHA-256."""
class NotFound(LookupError):
    pass
class Conflict(RuntimeError):
    """The request breaks a promotion rule or relies on outdated state."""

def root():
    return Path('models')/'registry'

def digest(data):
    return hashlib.sha256(data).hexdigest()

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def ref(row):
    """The part of a version or dataset that identifies it in a record."""
    return {k:row[k] for k in ('model','name','version','sha256') if k in row}

# Content-addressed files

def path(sha):
    return root()/'objects'/sha

def get(sha):
    """Return stored bytes only if they still match their identity."""
    try:
        data=path(sha).read_bytes()
    except OSError as exc:
        raise IntegrityError(f'Stored object {sha[:12]} is missing or unreadable') from exc
    if digest(data)!=sha:
        raise IntegrityError(f'Stored object {sha[:12]} failed SHA-256 verification')
    return data

def put(data):
    """Store bytes under their SHA-256. Rewrites a damaged copy, never a valid one."""
    sha=digest(data)
    try:
        get(sha)
        return sha
    except IntegrityError:
        if path(sha).exists():
            logging.warning('Replacing damaged stored object %s with a verified copy',sha[:12])
    path(sha).parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path(sha).parent,suffix='.tmp')
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp,0o444)
        os.replace(tmp,path(sha))
    except BaseException:
        os.unlink(tmp)
        raise
    return sha

# Database

def protect(db,*names):
    for table in names:
        for action in ('UPDATE','DELETE'):
            db.execute(f"CREATE TRIGGER {table}_{action} BEFORE {action} ON {table} BEGIN SELECT RAISE(ABORT,'registry history is immutable'); END")

@contextlib.contextmanager
def transaction():
    """One write-locked transaction, shared safely with other processes."""
    root().mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(root()/'registry.db',timeout=10,isolation_level=None)
    try:
        db.row_factory=sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        # Without this, INSERT OR REPLACE would delete rows without firing the triggers
        db.execute('PRAGMA recursive_triggers=ON')
        db.execute('BEGIN IMMEDIATE')
        try:
            found=db.execute('PRAGMA user_version').fetchone()[0]
            if found==0:
                for statement in schema.strip().splitlines():
                    db.execute(statement)
                protect(db,*tables)
            if found<2:
                # Registries from before BIL-004 gain a table. Their rows are not touched
                db.execute(candidates)
                protect(db,'candidates')
                db.execute('PRAGMA user_version=2')
            elif found!=2:
                raise RuntimeError(f'Registry schema {found} needs a newer application')
            yield db
        except BaseException:
            db.execute('ROLLBACK')
            raise
        db.execute('COMMIT')
    finally:
        db.close()

def row(found):
    return {**dict(found),'detail':json.loads(found['detail'])}

def dump(value):
    return json.dumps(value,sort_keys=True,allow_nan=False)

def lookup(db,model,number):
    found=db.execute('SELECT * FROM versions WHERE model=? AND version=?',(model,number)).fetchone()
    if not found:
        raise NotFound(f'Unknown version {model} v{number}')
    return row(found)

def members(db,release):
    found=db.execute('SELECT v.* FROM members m JOIN versions v ON v.id=m.version_id WHERE m.release_id=?',(release,))
    return {v['model']:row(v) for v in found}

def latest(db):
    return db.execute('SELECT * FROM releases ORDER BY id DESC LIMIT 1').fetchone()

def insert(db,table,key,name,data,**columns):
    """Add a version or dataset, or return the existing one with the same content."""
    sha=put(data)
    found=db.execute(f'SELECT * FROM {table} WHERE {key}=? AND sha256=?',(name,sha)).fetchone()
    if not found:
        number=db.execute(f'SELECT COALESCE(MAX(version),0)+1 FROM {table} WHERE {key}=?',(name,)).fetchone()[0]
        values={key:name,'version':number,'sha256':sha,'bytes':len(data),'created':now(),**columns}
        db.execute(f"INSERT INTO {table}({','.join(values)}) VALUES({','.join('?'*len(values))})",list(values.values()))
        found=db.execute(f'SELECT * FROM {table} WHERE {key}=? AND version=?',(name,number)).fetchone()
    return row(found)

def activate(db,action,versions,source=None,note=''):
    release=db.execute('INSERT INTO releases(action,source,note,created) VALUES(?,?,?,?)',(action,source,note,now())).lastrowid
    db.executemany('INSERT INTO members VALUES(?,?)',[(release,v['id']) for v in versions.values()])
    return release

# Operations

def adopt():
    """Import files placed directly in models/. The first import becomes release 1.

    Later, a file with new content becomes a candidate and never changes the active release.
    """
    with transaction() as db:
        found={}
        for model,name in seeds.items():
            file=Path('models')/name
            if file.exists():
                detail=dict(method=f'Imported from models/{name}. Its creation was not recorded.')
                found[model]=insert(db,'versions','model',model,file.read_bytes(),origin='imported',detail=dump(detail))
        if found and not latest(db):
            activate(db,'initial',found,note='Models present at first start. Not validated by the registry.')

def current():
    """The active release, as {'id': number, 'members': {model: version}}."""
    with transaction() as db:
        found=latest(db)
        if found:
            return dict(id=found['id'],members=members(db,found['id']))
    adopt()
    with transaction() as db:
        found=latest(db)
        return dict(id=found['id'],members=members(db,found['id'])) if found else dict(id=None,members={})

def version(model,number):
    with transaction() as db:
        return lookup(db,model,number)

def add_version(model,data,origin,experiment,detail):
    if model not in seeds:
        raise ValueError(f'Unknown model {model}')
    with transaction() as db:
        return insert(db,'versions','model',model,data,origin=origin,experiment=experiment,detail=dump(detail))

def dataset(name,number=None):
    """A dataset version, by default the latest."""
    with transaction() as db:
        found=db.execute('SELECT * FROM datasets WHERE name=? AND version=COALESCE(?,version) ORDER BY version DESC LIMIT 1',(name,number)).fetchone()
        if not found:
            raise NotFound(f'Unknown dataset {name}'+(f' v{number}' if number else ''))
        return row(found)

def add_dataset(name,data,detail):
    with transaction() as db:
        return insert(db,'datasets','name',name,data,detail=dump(detail))

def add_candidates(experiment,models):
    """Record the models of a study. Each needs a name, a family and the SHA-256 of its stored contents."""
    with transaction() as db:
        for m in models:
            get(m['sha256'])
            detail={k:v for k,v in m.items() if k not in ('name','family','sha256')}
            db.execute('INSERT INTO candidates(experiment,name,family,sha256,created,detail) VALUES(?,?,?,?,?,?)',(experiment,m['name'],m['family'],m['sha256'],now(),dump(detail)))

def add_validation(target,reference,preprocessing,passed,experiment,detail):
    with transaction() as db:
        db.execute('INSERT INTO validations(version_id,reference,preprocessing,passed,experiment,created,detail) VALUES(?,?,?,?,?,?,?)',(target['id'],reference and reference['sha256'],preprocessing,int(passed),experiment,now(),dump(detail)))

def torch_reference(target):
    """The PyTorch version that a derived version belongs to, or None if never established."""
    made=target['detail'].get('torch')
    if made:
        return version('torch',made['version'])
    with transaction() as db:
        found=db.execute("SELECT t.* FROM validations c JOIN versions t ON t.model='torch' AND t.sha256=c.reference WHERE c.version_id=? AND c.passed=1 ORDER BY c.id DESC LIMIT 1",(target['id'],)).fetchone()
        return found and row(found)

def require(db,expected):
    found=latest(db)
    if not found:
        raise Conflict('There is no active release')
    if expected is not None and expected!=found['id']:
        raise Conflict(f"Release {found['id']} is active, not release {expected}. Refresh and try again")
    return found['id']

def promote(changes,preprocessing,expected=None,note=''):
    """Activate validated versions, given as {model: version number}. Returns the new release number."""
    with transaction() as db:
        # A lab that started without any models has no release yet
        before=members(db,require(db,expected)) if latest(db) or expected is not None else {}
        after={**before,**{m:lookup(db,m,n) for m,n in changes.items()}}
        changed={m for m in after if m not in before or before[m]['id']!=after[m]['id']}
        if not changed:
            raise Conflict('These versions are already active')
        # A new PyTorch version invalidates every model derived from the old one
        check=changed|(derived&after.keys() if 'torch' in changed else set())
        # PyTorch first, so that its own failure is not reported as one of a derived model
        for m in sorted(check,key=lambda m:(m in derived,m)):
            v=after[m]
            get(v['sha256'])
            query='SELECT passed FROM validations WHERE version_id=? AND preprocessing=?'
            values=[v['id'],preprocessing]
            if m in derived:
                if 'torch' not in after:
                    raise Conflict(f'{m} needs an active PyTorch version')
                query+=' AND reference=?'
                values.append(after['torch']['sha256'])
            found=db.execute(query+' ORDER BY id DESC LIMIT 1',values).fetchone()
            if not found or not found['passed']:
                against=f" against torch v{after['torch']['version']}" if m in derived else ''
                raise Conflict(f"{m} v{v['version']} has {'failed' if found else 'no'} validation{against} with the current preprocessing")
        return activate(db,'promotion',after,note=note)

def rollback(target,expected=None,note=''):
    """Activate the models of an earlier release again. Returns the new release number."""
    with transaction() as db:
        active=require(db,expected)
        if not db.execute('SELECT 1 FROM releases WHERE id=?',(target,)).fetchone():
            raise NotFound(f'Unknown release {target}')
        after=members(db,target)
        if {v['id'] for v in after.values()}=={v['id'] for v in members(db,active).values()}:
            raise Conflict('These versions are already active')
        for v in after.values():
            get(v['sha256'])
        return activate(db,'rollback',after,source=target,note=note)

def overview():
    """The whole history: versions with their validations, releases and datasets."""
    current()
    with transaction() as db:
        checks={}
        for c in db.execute('SELECT * FROM validations ORDER BY id'):
            c=row(c)
            checks.setdefault(c.pop('version_id'),[]).append({**c,'passed':bool(c['passed'])})
        active=latest(db)
        return dict(
            active=active and active['id'],
            versions=[{**row(v),'validations':checks.get(v['id'],[])} for v in db.execute('SELECT * FROM versions ORDER BY model,version')],
            releases=[{**dict(r),'members':{m:v['version'] for m,v in members(db,r['id']).items()}} for r in db.execute('SELECT * FROM releases ORDER BY id DESC').fetchall()],
            datasets=[row(d) for d in db.execute('SELECT * FROM datasets ORDER BY name,version')],
            candidates=[row(c) for c in db.execute('SELECT * FROM candidates ORDER BY id')])

def verify():
    """Re-hash every stored object. Returns a list of problems, empty if none."""
    with transaction() as db:
        problems=[r[0] for r in db.execute('PRAGMA integrity_check') if r[0]!='ok']
        problems+=[f'Broken reference in {r[0]}' for r in db.execute('PRAGMA foreign_key_check')]
        known={r[0] for t in ('versions','datasets','candidates') for r in db.execute(f'SELECT sha256 FROM {t}')}
        known|={m for r in db.execute('SELECT detail FROM datasets') if (m:=json.loads(r[0]).get('manifest'))}
    stored={p.name for p in (root()/'objects').glob('*') if p.suffix!='.tmp'}
    for sha in sorted(known|stored):
        try:
            get(sha)
        except IntegrityError as exc:
            problems.append(str(exc))
    return problems
