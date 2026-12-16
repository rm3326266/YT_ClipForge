import tempfile, unittest, shutil, subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock
from fastapi.testclient import TestClient
from app import job_manager as jm, transcriber as tr, dev_settings as ds, editor
from app.models import VideoJob, ClipCandidate, WordTiming, RenderSettings, AnalyzeRequest
from app.captions import generate_ass_subtitles, caption_draft
from app.caption_text import roman_text
from app.server import app

class CaptionTests(unittest.TestCase):
    def test_roman_text_and_banner_removal(self):
        self.assertEqual(roman_text('आज meeting है।'),'aaj meeting hai.')
        self.assertEqual(roman_text('क्या scene है?'),'kya scene hai?')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'captions.ass'
            generate_ass_subtitles(p,[WordTiming(word='आज meeting है',start=3,end=5)],2,5,hook_text='NEVER SHOW THIS',show_hook_banner=True,manual=True)
            text=p.read_text();self.assertNotIn('HookBanner',text);self.assertNotIn('NEVER SHOW THIS',text);self.assertIn('aaj meeting hai',text);self.assertIn('0:00:01.00,0:00:03.00',text);self.assertTrue(text.isascii())
    def test_apex_model_repo_and_decode_settings(self):
        self.assertEqual(AnalyzeRequest(whisper_model='hinglish-apex').whisper_model,'hinglish-apex')
        self.assertIn('anchor-hinglish-apex-ct2',ds.MODEL_REPOS['hinglish-apex'])
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'source.mp4';source.write_bytes(b'fixture');model=Mock();model.transcribe.return_value=([SimpleNamespace(text='kya scene hai',words=[SimpleNamespace(word='kya',start=.2,end=.6)])],None)
            with patch.object(tr,'DATA_DIR',Path(d)),patch.object(tr,'_extract_wav_slice'),patch.object(tr,'_get_whisper_model',return_value=(model,'cpu')):
                text,words=tr.transcribe_clip_range(source,2,4,'hinglish-apex')
                self.assertEqual(text,'kya scene hai');self.assertEqual(words[0].start,2.2)
                kwargs=model.transcribe.call_args.kwargs;self.assertEqual(kwargs['language'],'en');self.assertEqual(kwargs['task'],'transcribe');self.assertTrue(kwargs['word_timestamps']);self.assertEqual(kwargs['beam_size'],5)
    def test_manual_save_delete_restore_persistence_and_trim(self):
        with tempfile.TemporaryDirectory() as d,patch.object(jm,'JOBS_DIR',Path(d)/'jobs'),patch.object(jm,'_JOBS',{}):
            job=VideoJob(job_id='abcd1234',url='',video_id='x',title='Talk',duration=20,status='ready',clips=[ClipCandidate(id='clip_1',index=1,start=2,end=9,duration=7,score=80,words=[WordTiming(word='क्या',start=3,end=4),WordTiming(word='scene',start=4,end=5)],render_status='done',export_url='/old')]);jm._save_job(job)
            c=TestClient(app);url='/api/jobs/abcd1234/clips/clip_1'
            self.assertEqual(c.get(url+'/captions').json()[0]['word'],'kya scene')
            self.assertEqual(c.patch(url,json={'caption_overrides':[{'word':'New line','start':3,'end':6},{'word':'Overlap','start':5,'end':7}]}).status_code,400)
            result=c.patch(url,json={'caption_overrides':[{'word':'New line','start':3,'end':6}]}).json();self.assertIsNone(result['export_url']);self.assertEqual(result['caption_overrides'][0]['word'],'New line');self.assertEqual(result['words'][0]['word'],'क्या')
            jm._JOBS.clear();self.assertEqual(c.get(url+'/captions').json()[0]['word'],'New line')
            result=c.patch(url,json={'start':4,'end':8}).json();self.assertEqual(result['caption_overrides'][0]['start'],4)
            self.assertEqual(c.patch(url,json={'caption_overrides':[]}).json()['caption_overrides'],[]);jm._JOBS.clear();self.assertEqual(c.get(url+'/captions').json(),[])
            self.assertIsNone(c.patch(url,json={'caption_overrides':None}).json()['caption_overrides'])
    def test_manual_render_and_no_captions(self):
        from app.config import get_ffmpeg_exe
        with tempfile.TemporaryDirectory() as d,patch.object(editor,'EXPORTS_DIR',Path(d)/'exports'):
            source=Path(d)/'video.mp4';subprocess.run([get_ffmpeg_exe(),'-v','error','-y','-f','lavfi','-i','color=c=blue:s=320x240:r=24:d=2','-f','lavfi','-i','anullsrc=r=44100:cl=mono','-shortest','-c:v','libx264','-threads','1','-c:a','aac',str(source)],check=True,timeout=20)
            clip=ClipCandidate(id='clip_1',index=1,start=0,end=2,duration=2,score=80,hook_text='NO BANNER',words=[WordTiming(word='Automatic',start=0,end=1)],caption_overrides=[WordTiming(word='Kya scene hai?',start=.1,end=1.8)])
            settings=RenderSettings(layout='smart_crop',resolution=720,performance='fast',encoder='cpu',face_tracking='off',filter_preset='none',normalize_audio=False,show_hook_banner=True)
            with patch.object(editor,'generate_ass_subtitles',wraps=generate_ass_subtitles) as gen:
                out=editor.render_short_clip(source,'test',clip,settings);self.assertGreater(out.stat().st_size,1000);self.assertTrue(gen.call_args.kwargs['manual']);self.assertEqual(gen.call_args.kwargs['words'][0].word,'Kya scene hai?')
                gen.reset_mock();clip.caption_overrides=[];out=editor.render_short_clip(source,'test',clip,settings);self.assertGreater(out.stat().st_size,1000);gen.assert_not_called()

try:from playwright.sync_api import sync_playwright
except ImportError:sync_playwright=None
@unittest.skipIf(sync_playwright is None or not shutil.which('chromium'),'Chromium not installed')
class CaptionUI(unittest.TestCase):
    def test_editor_manual_flow(self):
        static=Path(__file__).resolve().parents[1]/'app'/'static'
        import re
        html=re.sub(r'<script[^>]*src="/static/[^\"]+"[^>]*></script>','',(static/'index.html').read_text())
        with sync_playwright() as pw:
            browser=pw.chromium.launch(headless=True,executable_path=shutil.which('chromium'),args=['--no-sandbox']);p=browser.new_page(viewport={'width':800,'height':500});p.set_default_timeout(5000);errors=[];p.on('pageerror',lambda e:errors.append(str(e)));p.set_content(html);p.add_style_tag(content=(static/'styles.css').read_text())
            p.evaluate('''()=>{window.fetch=async(path,opts)=>({ok:true,json:async()=>{if(path.endsWith('/captions'))return [{word:'kya scene',start:3,end:5}];if(opts?.method==='PATCH'){window.sent=JSON.parse(opts.body);return {...window.clip,...window.sent,render_status:'idle',export_url:null};}if(path==='/api/system')return {large_v3_installed:true,hinglish_apex_installed:true,encoders:{libx264:{ok:true,speed:4}},presets:[],content_profiles:{}};return [];}});}''')
            p.add_script_tag(content=(static/'app.js').read_text());p.evaluate('''()=>{window.clip={id:'clip_1',index:1,start:2,end:9,duration:7,score:88,status:'accepted',signals:[],words:[],caption_overrides:null};window.j={job_id:'abcd1234',pipeline:'ai_first',status:'ready',progress:100,title:'Talk',duration:20,message:'Review',video_stream_url:'/video',clips:[clip],speaker:{}};renderJob(j);}''')
            p.locator('.edit-captions').click();p.locator('.caption-dialog').wait_for();self.assertEqual(p.locator('.cap-text').input_value(),'kya scene');p.locator('.cap-text').fill('New Hinglish line');p.locator('.cap-save').click();p.wait_for_function("window.sent?.caption_overrides?.[0]?.word==='New Hinglish line'");p.locator('.caption-dialog').wait_for(state='detached');self.assertEqual(p.locator('.hook-input').count(),0);self.assertEqual(p.locator('#showHookBanner').count(),0);self.assertEqual(errors,[]);browser.close()
