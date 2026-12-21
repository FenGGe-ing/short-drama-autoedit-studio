"""Generate path-free short-SFX lookup hints from a supplied read-only index."""
from contextlib import closing
import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'engine'))
import sound_library as library


def build(database,output):
    source=Path(database).resolve(strict=True);target=Path(output).resolve()
    if source==target:raise ValueError('output cannot overwrite the source index')
    wal=source.with_name(source.name+'-wal')
    if wal.exists() and wal.stat().st_size:raise ValueError('source has an active WAL')
    before=source.stat();uses={}
    with closing(sqlite3.connect(source.as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        for digest,category,subcategory,effects,filename in db.execute(
            "SELECT sha256,category,subcategory,sfx_types,filename FROM assets "
            "WHERE kind='sfx' AND available=1 AND playable=1 "
            "AND duration_sec>=0.12 AND duration_sec<=6 ORDER BY sha256"
        ):
            if not isinstance(digest,str) or not re.fullmatch(r'[0-9a-f]{64}',digest):
                raise ValueError('invalid source SHA-256')
            if not all(isinstance(v,str) for v in (category,subcategory,effects,filename)):
                continue
            # Filename is only a negative/conflict check during generation; it
            # is never stored and cannot positively establish a use or identity.
            hint={'category':category,'subcategory':subcategory,'sfx_types':effects}
            row={'path':filename,'category':' '.join((category,subcategory,effects)),'_catalog_use':hint}
            family=library._catalog_use_family(row)
            if not family or library._palette_match(row)[0]!=family:
                continue
            if digest in uses and uses[digest]!=family:raise ValueError('conflicting source identity')
            uses[digest]=family
    after=source.stat()
    if (before.st_size,before.st_mtime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino) or wal.exists() and wal.stat().st_size:
        raise ValueError('source index changed during generation')
    raw=json.dumps({'schema_version':1,'uses':uses},ensure_ascii=False,sort_keys=True,
                   separators=(',',':'),allow_nan=False).encode('utf-8')
    if len(raw)>library._REFERENCE_USE_MAX_BYTES:raise ValueError('reference exceeds loader limit')
    buf=io.BytesIO()
    with gzip.GzipFile(fileobj=buf,filename='',mode='wb',mtime=0,compresslevel=9) as stream:
        stream.write(raw)
    data=buf.getvalue();tmp=None
    try:
        with tempfile.NamedTemporaryFile('wb',prefix='.sfx-use-',suffix='.tmp',dir=target.parent,delete=False) as stream:
            tmp=Path(stream.name);stream.write(data);stream.flush();os.fsync(stream.fileno())
        os.replace(tmp,target)
    finally:
        if tmp is not None and tmp.exists():tmp.unlink()
    counts={family:sum(v==family for v in uses.values()) for family in library._CATALOG_USE_RULES}
    return {'count':len(uses),'by_use':counts,'gzip_bytes':len(data),
            'gzip_sha256':hashlib.sha256(data).hexdigest(),'json_sha256':hashlib.sha256(raw).hexdigest()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();print(json.dumps(build(args.database,args.output),ensure_ascii=False,sort_keys=True))


if __name__=='__main__':main()
