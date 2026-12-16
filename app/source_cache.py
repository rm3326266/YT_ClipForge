"""Stable YouTube identity for already authorized local media."""
import re
from urllib.parse import urlsplit, parse_qs

def youtube_id(url):
    try:
        u=urlsplit(url)
        if u.scheme!='https' or u.username or u.password or u.port not in (None,443): return None
        if u.hostname=='youtu.be': value=u.path.strip('/')
        elif u.hostname in ('youtube.com','www.youtube.com','m.youtube.com'):
            if u.path=='/watch': value=parse_qs(u.query).get('v',[''])[0]
            elif re.fullmatch(r'/(shorts|live|embed)/[^/]+/?',u.path): value=u.path.strip('/').split('/')[1]
            else: return None
        else: return None
        return value if re.fullmatch(r'[A-Za-z0-9_-]{11}',value) else None
    except (ValueError,TypeError): return None
