"""Optional browser regression test: pip install playwright; playwright install chromium."""
import shutil, time, unittest
from pathlib import Path
try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None
STATIC=Path(__file__).resolve().parents[1]/'app'/'static'

@unittest.skipIf(sync_playwright is None, "Optional Playwright browser test")
class DashboardTest(unittest.TestCase):
 def test_job_lifecycle(self):
    clip=dict(id='clip_1',index=1,start=2,end=25,duration=23,score=90,status='accepted',signals=['Speech hook'],hook_text='Example',title_idea='Example Short',transcript_preview='Example transcript',render_status='idle',render_progress=0)
    job=dict(job_id='abcd1234',title='Example podcast',channel='Local video',duration=90,thumbnail='',has_heatmap=False,video_stream_url='/api/jobs/abcd1234/video',clips=[clip],status='ready',progress=100,message='Review clips',warnings=[])
    errors=[]
    with sync_playwright() as pw:
      browser=pw.chromium.launch(headless=True,executable_path=shutil.which('chromium') or None,args=['--no-sandbox'])
      p=browser.new_page(viewport={'width':1380,'height':880});p.on('pageerror',lambda err:errors.append(str(err)))
      html=(STATIC/'index.html').read_text().replace('<script src="/static/app.js?v=402"></script>','').replace('<script src="/static/developer.js?v=402"></script>','').replace('<link rel="stylesheet" href="/static/styles.css?v=402" />','')
      p.set_default_timeout(5000);p.set_content(html);p.add_style_tag(content=(STATIC/'styles.css').read_text())
      p.evaluate('(job)=>{window.mockJob=job;}',job)
      p.evaluate("""()=>{
        window.fetch=async (path,opts={})=>{
          let j=window.mockJob, data=j;
          if(path==='/api/system')data={encoders:{libx264:{ok:true,speed:4,error:''},h264_qsv:{ok:true,speed:2,error:''},h264_nvenc:{ok:false,speed:0,error:'Missing DLL'}},has_nvenc:false,presets:[{key:'none',label:'Raw',description:'None'}],content_profiles:{}};
          else if(path==='/api/jobs')data=[j];
          else if(path==='/api/projects')data=[{job_id:j.job_id,name:'Saved episode',title:j.title,status:j.status,progress:j.progress,duration:j.duration,clip_count:1,accepted_count:1,exported_count:0,source_available:true,message:j.message}];
          else if(path==='/api/library')data=[{id:1,title:'Cached podcast',duration:90,project_count:1,available:true,channel:'Local source'}];
          else if(path.includes('/transcript?'))data={segments:[{id:0,start:2,end:12,text:'Quiet insight',speaker:'SPEAKER_00'},{id:1,start:12,end:25,text:'Useful conclusion',speaker:'SPEAKER_01'}],total:2,speakers:['SPEAKER_00','SPEAKER_01'],full_transcript:true};
          else if(path.endsWith('/transcript/clip')){window.transcriptSave=JSON.parse(opts.body);}
          else if(path.endsWith('/render')){Object.assign(j,{status:'rendering',progress:0,message:'Clip 1/1: Encoding'});Object.assign(j.clips[0],{render_status:'rendering',render_stage:'Encoding',encoder_used:'libx264'});}
          else if(path.endsWith('/cancel')){Object.assign(j,{status:'cancelled',message:'Cancelled'});j.clips[0].render_status='cancelled';}
          else if(path.endsWith('/analyze')){Object.assign(j,{status:'downloading',progress:12,clips:[],message:'Preparing source',transfer:{phase:'downloading',percent:25,downloaded_bytes:1024,total_bytes:4096,speed_bps:100,session_bytes:1024}});}
          return {ok:true,json:async()=>JSON.parse(JSON.stringify(data))};
        };
        window.XMLHttpRequest=class{constructor(){this.upload={};this.status=200;}open(){} send(){this.upload.onprogress({lengthComputable:true,loaded:4,total:4});Object.assign(window.mockJob,{status:'analyzing',progress:52,clips:[],error:null,message:'Scanning audio'});this.responseText=JSON.stringify(window.mockJob);this.onload();}abort(){this.onabort();}};
      }""")
      p.add_script_tag(content=(STATIC/'app.js').read_text())
      def text(id, expected):p.wait_for_function('(args)=>document.getElementById(args[0]).textContent===args[1]',arg=[id,expected])
      def footer():
        b=p.locator('#statusBanner').bounding_box();self.assertAlmostEqual(b['y']+b['height'],880,delta=2)
      p.locator('#projectHub summary').click();p.get_by_text('Saved episode',exact=True).wait_for()
      p.locator('#hubSearch').fill('no match');p.get_by_text('No matching results.',exact=True).wait_for();p.locator('#hubSearch').fill('')
      p.locator('#libraryView').click();p.get_by_text('Cached podcast',exact=True).wait_for();self.assertTrue(p.get_by_role('button',name='New project from video').is_disabled())
      p.locator('#rights').check();self.assertTrue(p.get_by_role('button',name='New project from video').is_enabled());p.locator('#rights').uncheck()
      p.locator('#projectsView').click();p.get_by_role('button',name='Open project').click();p.locator('.clip-card').wait_for();p.locator('#projectHub summary').click()
      p.locator('#recentJobs').select_option('abcd1234');p.locator('.clip-card').wait_for();footer();
      p.locator('#transcriptPanel summary').click();p.get_by_text('Quiet insight',exact=True).wait_for();p.locator('#transcriptSearch').fill('insight');p.locator('#transcriptFind').click();p.locator('#transcriptSpeaker').select_option('SPEAKER_00');p.get_by_role('button',name='Set start').first.click();p.get_by_role('button',name='Set end').last.click();p.locator('#transcriptTarget').select_option('clip_1');p.locator('#transcriptSave').click();p.wait_for_function('window.transcriptSave?.first_id===0 && window.transcriptSave?.last_id===1 && window.transcriptSave?.clip_id=== "clip_1"');p.locator('#transcriptPanel summary').click();
      p.locator('#renderBtn').click();p.locator('#renderPanel').wait_for()
      p.evaluate("window.originalVideo=document.querySelector('.clip-card video');window.originalCard=document.querySelector('.clip-card')")
      for n in (15,35,65):
        p.evaluate('(n)=>{window.mockJob.progress=n;Object.assign(window.mockJob.clips[0],{render_progress:n,eta_seconds:25,encode_speed:2.5});}',n);text('overallPercent',f'{n}%');footer()
        self.assertTrue(p.evaluate("window.originalVideo===document.querySelector('.clip-card video')&&window.originalCard===document.querySelector('.clip-card')"))
        for sel in ('#analyzeBtn','#importBtn','#recentJobs','#encoder','#renderBtn','.accept-btn','.start-input','#selectVisibleBtn'):self.assertTrue(p.locator(sel).first.is_disabled(),sel)
      p.evaluate("Object.assign(window.mockJob,{status:'done',progress:100,message:'Finished 1/1 Shorts.'});Object.assign(window.mockJob.clips[0],{render_status:'done',export_url:'/api/jobs/abcd1234/exports/clip_1'});");text('statusTitle','EXPORT COMPLETE');self.assertTrue(p.locator('#bundleBtn').is_enabled());self.assertTrue(p.locator('.toggle-export-btn').is_enabled());footer()
      p.locator('#renderBtn').click();p.locator('#renderPanel').wait_for();p.locator('#cancelBtn').click();text('statusTitle','CANCELLED');self.assertTrue(p.locator('#renderBtn').is_enabled())
      p.locator('#rights').check();p.locator('#urlInput').fill('https://youtube.com/watch?v=example');p.locator('#analyzeBtn').click();p.locator('#transferPanel').wait_for();footer();self.assertTrue(p.locator('#whisper').is_disabled())
      p.evaluate('(a)=>Object.assign(window.mockJob,a)',dict(status='analyzing',progress=65,analysis=dict(stage='Transcribing shortlisted windows',device='NVIDIA CUDA',percent=50,processed_seconds=15,total_seconds=30,speed=3,eta_seconds=5,stage_elapsed=5,started_at=time.time()-5,updated_at=time.time())));p.locator('#analysisPanel').wait_for();self.assertTrue(p.locator('#transferPanel').is_hidden());text('analysisDevice','NVIDIA CUDA');footer()
      p.evaluate("Object.assign(window.mockJob,{status:'error',error:'Example failure',progress:70})");text('statusTitle','JOB FAILED');self.assertTrue(p.locator('#analyzeBtn').is_enabled());self.assertTrue(p.locator('#analysisPanel').is_hidden())
      p.locator('#localFile').set_input_files({'name':'test.mp4','mimeType':'video/mp4','buffer':b'test media'});text('statusTitle','ANALYZING');self.assertTrue(p.locator('#importBtn').is_disabled());footer();browser.close()
    self.assertEqual(errors,[])

if __name__=='__main__':unittest.main()
