import fs from 'node:fs/promises';
import { pathToFileURL } from 'node:url';
import path from 'node:path';
const { Presentation, PresentationFile } = await import(pathToFileURL('C:\\Program Files\\WindowsApps\\OpenAI.CodexPrimaryRuntime.v26-1112-737-0_26.1112.737.0_x64__3k8sg7r9htsxt\\dependencies\\node\\node_modules\\@oai\\artifact-tool\\dist\\artifact_tool.mjs').href);

const out = 'C:/Users/Dhanush VR/Documents/Infosys_Springboard_AI_Intern/ted_talks_recommandation_system/deliverables';
await fs.mkdir(out, { recursive: true });
const p = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const slides = [
  ['TED Talk Discovery', 'A content-based recommender with curated TED links', ['Infosys Springboard project', '4,609 talks in the local catalog']],
  ['The discovery problem', 'A large catalog makes relevant talks hard to find', ['Search by title, speaker, topic, or text', 'Start from a talk the viewer liked', 'Explain recommendations with shared text themes']],
  ['Data and preparation', 'The catalog supports content modeling, not user behavior modeling', ['4,609 talks; 52 source columns', 'Text: title, description, tags, transcript', 'Missing transcripts are retained; empty titles/text are handled', 'No ratings or watch-history events are present']],
  ['Recommendation method', 'TF-IDF ranks similar talks; TED links add a modest hybrid signal', ['Unigrams and bigrams; English stop words', 'Sparse TF-IDF matrix: 4,609 × 10,000', 'Cosine similarity ranks content matches', 'Curated related-talk edges receive a small ranking boost']],
  ['Evaluation and limits', 'Proxy scores are useful for debugging, not user satisfaction claims', ['100 seeded talks; shared tags define proxy relevance', 'At K=5, hybrid proxy NDCG = 0.9385; content = 0.9247', 'Tags also occur in model text, so evaluation is optimistic', 'True collaborative filtering needs user-item interaction logs']],
  ['Streamlit experience', 'One interface supports discovery and session-level personalization', ['Search and filter talks by topic, duration, and views', 'Select a seed talk and review ranked recommendations', 'Save talks to a temporary watchlist', 'Run: streamlit run 06_streamlit_app.py']],
  ['Deployment and next steps', 'Package matching data and model artifacts together', ['Run Module 2 preprocessing, then Module 3 feature engineering', 'Keep feature CSV, vectorizer, and matrix from one build', 'Deploy with Streamlit and provide the dataset/artifacts', 'Collect consented interactions for future behavior-based models']],
];
function box(slide, text, x, y, w, h, size, color, bold=false) {
  const s=slide.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});
  s.text=text; s.text.style={fontFamily:'Aptos',fontSize:size,color,bold,wrap:true}; return s;
}
for (let i=0;i<slides.length;i++) {
  const [title,sub,bullets]=slides[i]; const s=p.slides.add(); s.background.fill='#0B1018';
  box(s,`TED TALKS  /  PROJECT ${String(i+1).padStart(2,'0')}`,72,42,720,26,14,'#F25C54',true);
  box(s,title,72,112,1110,78,42,'#F4F6FA',true);
  box(s,sub,72,205,1080,62,22,'#AEB8C8',false);
  bullets.forEach((b,j)=>{ box(s,'•',92,310+j*72,28,38,24,'#F25C54',true); box(s,b,132,307+j*72,1030,54,21,'#F4F6FA',false); });
  box(s,'TED TALKS RECOMMENDER  |  LOCAL DATASET',72,675,850,20,11,'#7F8A9B',false);
  s.speakerNotes.text='Source: project plan supplied by the user. Dataset and evaluation values come from the local project artifacts. Proxy metrics are not user satisfaction measures.';
  const png=await p.export({slide:s,format:'png',scale:1}); await fs.writeFile(`${out}/slide-${String(i+1).padStart(2,'0')}.png`,new Uint8Array(await png.arrayBuffer()));
}
const pptx=await PresentationFile.exportPptx(p);
const workspaceDir='C:/Users/Dhanush VR/Documents/Infosys_Springboard_AI_Intern/ted_talks_recommandation_system';
const skillDir='C:/Users/Dhanush VR/.codex/plugins/cache/openai-primary-runtime/presentations/26.1112.11217/skills/presentations';
const stage=path.join(workspaceDir,'.codex-finalizer'); await fs.mkdir(stage,{recursive:true});
const candidate=path.join(stage,'candidate.pptx'); await pptx.save(candidate);
const { finalizePresentation }=await import(pathToFileURL(path.join(skillDir,'container_tools/artifact_tool_utils.mjs')).href);
await finalizePresentation({workspaceDir,candidatePath:candidate,finalPath:path.join(out,'TED_Talk_Recommender_Final.pptx'),pythonExecutable:'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1112-737-0_26.1112.737.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe',integrityValidatorPath:path.join(skillDir,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skillDir,'container_tools/inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit'],verifyArtifactToolImport:true,receiptPath:path.join(stage,'presentation.validation.json')});
