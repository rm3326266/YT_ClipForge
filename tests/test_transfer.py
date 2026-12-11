import tempfile, unittest, types, sys
from pathlib import Path
from unittest.mock import patch
from app.extractor import DownloadTelemetry, source_format, download_youtube_video
from app.models import AnalyzeRequest, VideoJob

class TransferTests(unittest.TestCase):
    def test_resolution_cap(self):
        self.assertEqual(AnalyzeRequest().source_resolution,720)
        for height in (480,720,1080):
            self.assertIn(f'height<={height}', source_format(height))
            self.assertNotIn('/best', source_format(height).replace('/best[','/capped[').replace('/bestvideo[','/capped['))
        with self.assertRaises(ValueError):source_format(2160)
        with self.assertRaises(ValueError):AnalyzeRequest(source_resolution=2160)

    def test_exact_and_estimated_transfer(self):
        t=DownloadTelemetry()
        r=t.update(dict(status='downloading',filename='video',downloaded_bytes=50,total_bytes_estimate=200,speed=10,eta=15))
        self.assertEqual((r['percent'],r['session_bytes'],r['speed_bps'],r['eta_seconds']),(25,50,10,15))
        self.assertTrue(r['estimated'])
        r=t.update(dict(status='downloading',filename='video',downloaded_bytes=100,total_bytes=200))
        self.assertEqual(r['percent'],50);self.assertFalse(r['estimated'])
        r=t.update(dict(status='finished',filename='video',downloaded_bytes=200,total_bytes=200))
        self.assertIsNone(r['speed_bps']);self.assertEqual(r['session_bytes'],200)
        r=t.update(dict(status='downloading',filename='audio',downloaded_bytes=10,total_bytes=30,info_dict={'vcodec':'none'}))
        self.assertEqual(r['file_label'],'Audio');self.assertEqual(r['session_bytes'],210);self.assertEqual(r['total_bytes'],30)

    def test_missing_metadata_and_invalid_numbers(self):
        t=DownloadTelemetry();r=t.update(dict(status='downloading',downloaded_bytes=15,speed=float('nan'),eta=-1))
        self.assertIsNone(r['percent']);self.assertIsNone(r['speed_bps']);self.assertIsNone(r['eta_seconds'])
        self.assertEqual(r['downloaded_bytes'],15)
        self.assertIsNone(t.update({'status':'unknown'}))

    def test_download_hooks_end_to_end_simulated(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);stats=[];progress=[];opts={}
            class FakeDL:
                def __init__(self,options):opts.update(options)
                def __enter__(self):return self
                def __exit__(self,*a):pass
                def extract_info(self,url,download):
                    hook=opts['progress_hooks'][0]
                    hook(dict(status='downloading',filename='v',downloaded_bytes=40,total_bytes=100,speed=5,eta=12))
                    hook(dict(status='finished',filename='v',downloaded_bytes=100))
                    hook(dict(status='downloading',filename='a',downloaded_bytes=5,total_bytes=20))
                    hook(dict(status='finished',filename='a',downloaded_bytes=20))
                    opts['postprocessor_hooks'][0]({'status':'started'})
                    (root/'test'/'video.mp4').write_bytes(b'fake media')
                    return {'id':'video','duration':20}
                def prepare_filename(self,info):return str(root/'test'/'video.mp4')
            fake=types.SimpleNamespace(YoutubeDL=FakeDL,utils=types.SimpleNamespace(match_filter_func=lambda x:x,DownloadError=RuntimeError))
            with patch.dict(sys.modules,{'yt_dlp':fake}),patch('app.extractor.DOWNLOADS_DIR',root):
                result=download_youtube_video('https://youtu.be/example','test',lambda *args:progress.append(args),480,stats.append)
            self.assertEqual(stats[-1]['phase'],'complete');self.assertEqual(stats[-1]['session_bytes'],120)
            self.assertEqual(stats[-1]['output_bytes'],10);self.assertEqual(stats[-2]['phase'],'merging')
            self.assertFalse(opts['writesubtitles']);self.assertIn('height<=480',opts['format']);self.assertTrue(result['video_path'].exists())

    def test_old_job_schema(self):
        job=VideoJob(job_id='abcdef12',url='',video_id='',title='Old project')
        self.assertEqual(job.transfer,{});self.assertIsNone(job.source_resolution)

if __name__=='__main__':unittest.main()
