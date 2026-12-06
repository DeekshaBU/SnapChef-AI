import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[key]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import streamlit as st
from PIL import Image
import io, json
st.set_page_config(page_title='SnapChef AI', page_icon='🍲', layout='wide')
st.title('SnapChef AI')
st.caption('Multimodal recipe assistant · Hybrid retrieval · Agentic RAG')
st.info('AI-generated suggestions, not verified original recipes. Confirm ingredients, allergies and safe cooking temperatures yourself.')
@st.cache_resource
def load_engine():
    import snapchef_engine
    return snapchef_engine
mode=st.radio('Photo type',['Prepared dish','Available ingredients'],horizontal=True)
file=st.file_uploader('Upload a food photograph',type=['jpg','jpeg','png','webp'])
if file:
    raw=file.getvalue()
    try:
        im=Image.open(io.BytesIO(raw)); im.verify()
        if len(raw)>10*1024*1024: raise ValueError('Please use an image under 10 MB.')
        st.image(raw,width=350)
    except Exception as e:
        st.error('Invalid or oversized image.'); st.stop()
    import hashlib
    signature=(hashlib.sha256(raw).hexdigest(),mode)
    if st.button('Generate recipe',type='primary'):
        try:
            with st.spinner('Loading models and analyzing your photo…'):
                engine=load_engine()
                state=engine.analyze_image(raw,mode)
                st.session_state['result']=(signature,state)
        except Exception as e:
            st.error(f'Generation failed ({type(e).__name__}). Check API billing, key, model access and local files. See terminal for local diagnostics.')
            import traceback; traceback.print_exc()
    saved=st.session_state.get('result')
    if saved and saved[0]==signature:
        s=saved[1]; r=s['recipe']; v=s['vision']
        if s['status']=='needs_review': st.warning('Needs review: retrieval evidence or structural checks were insufficient.')
        else: st.success('Structural checks passed; factual accuracy is not guaranteed.')
        a,b,c=st.columns(3); a.metric('Evidence overlap',f"{s['coverage']:.0%}"); b.metric('Retrieval retries',s['attempt']); c.metric('Sources cited',len(r['source_recipe_ids']))
        st.header(r['title'])
        left,right=st.columns(2)
        with left:
            st.subheader('Ingredients')
            for item in r['ingredients']: st.write('• '+item)
        with right:
            st.subheader('Instructions')
            for i,item in enumerate(r['instructions'],1): st.write(f'{i}. {item}')
        with st.expander('Image observations and uncertainty'):
            st.json(v)
        with st.expander('Assumptions and safety notes'):
            for item in r['assumptions']+r['safety_notes']: st.write('• '+item)
        with st.expander('Retrieved sources and agent trace'):
            engine=load_engine()
            for j in s['ids']:
                row=engine.recipes.iloc[j]; st.write(row['recipe_id']+' — '+row['title'])
            st.write('Cited IDs:',r['source_recipe_ids']); st.dataframe(s['trace']); st.write(r['grounding_notes'])
        st.download_button('Download recipe JSON',json.dumps(r,indent=2,ensure_ascii=False),'snapchef_recipe.json','application/json')
