"""Optional explicit OAuth upload/metrics CLI. Run only with ClipForge closed."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from pathlib import Path
from app.job_manager import get_job, _save_job, write_metadata, _editable

def main():
    p=argparse.ArgumentParser(description='Publish an approved ClipForge export or fetch its YouTube metrics')
    p.add_argument('action',choices=['upload','metrics']); p.add_argument('job'); p.add_argument('clip')
    p.add_argument('--credentials',default='client_secrets.json'); p.add_argument('--privacy',choices=['private','unlisted','public'],default='private')
    p.add_argument('--publish-at',help='Future ISO 8601 timestamp with timezone, private uploads only')
    p.add_argument('--made-for-kids',choices=['yes','no'],help='Required for upload; choose according to the actual content')
    args=p.parse_args()
    job=get_job(args.job)
    if not job: p.error('Job not found')
    _editable(job)
    clip=next((c for c in job.clips if c.id==args.clip),None)
    if not clip:p.error('Clip not found')
    if args.action=='upload':
        if not job.authorized or clip.status.value!='accepted' or clip.render_status!='done' or not clip.export_path or not Path(clip.export_path).is_file():p.error('Only completed, accepted exports from authorized media can be uploaded.')
        if clip.published_id:p.error('Already uploaded. Refusing duplicate.')
        if args.made_for_kids is None:p.error('Specify --made-for-kids yes or no after reviewing the video.')
        if args.publish_at:
            try: dt=datetime.fromisoformat(args.publish_at.replace('Z','+00:00'))
            except ValueError:p.error('Invalid publish time')
            if args.privacy!='private' or dt.tzinfo is None or dt<=datetime.now(timezone.utc):p.error('Schedule a future timezone-aware time with private privacy.')
        print('Title:',clip.title_idea,'\nFile:',clip.export_path,'\nPrivacy:',args.privacy,'\nSchedule:',args.publish_at or 'None')
        if input('Confirm you have rights to publish, have reviewed the content and wish to upload. Type UPLOAD: ')!='UPLOAD':return
    elif not clip.published_id:p.error('No published video ID stored')
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload
    scope='https://www.googleapis.com/auth/youtube.upload' if args.action=='upload' else 'https://www.googleapis.com/auth/youtube.readonly'
    credentials=InstalledAppFlow.from_client_secrets_file(args.credentials,[scope]).run_local_server(port=0)
    yt=build('youtube','v3',credentials=credentials)
    if args.action=='upload':
        status={'privacyStatus':args.privacy,'selfDeclaredMadeForKids':args.made_for_kids=='yes'}
        if args.publish_at:status['publishAt']=dt.isoformat()
        title=clip.title_idea.replace('<','').replace('>','').strip()[:100] or 'ClipForge Short'
        req=yt.videos().insert(part='snippet,status',body={'snippet':{'title':title,'description':(clip.transcript_preview+'\n\n#shorts')[:5000]},'status':status},media_body=MediaFileUpload(clip.export_path,mimetype='video/mp4',chunksize=8*1024*1024,resumable=True))
        response=None
        while response is None:
            progress,response=req.next_chunk()
            if progress:print(f'Uploaded {progress.progress()*100:.0f}%')
        clip.published_id=response['id']; print('Uploaded video ID:',clip.published_id)
    else:
        items=yt.videos().list(part='statistics',id=clip.published_id).execute().get('items',[])
        if not items:raise RuntimeError('Video is not accessible')
        s=items[0]['statistics']; clip.metrics={k:int(s[key]) for k,key in [('views','viewCount'),('likes','likeCount'),('comments','commentCount')] if key in s}; print(clip.metrics)
    _save_job(job);write_metadata(job)
if __name__=='__main__':main()
