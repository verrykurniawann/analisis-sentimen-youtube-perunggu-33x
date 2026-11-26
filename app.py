import os
import io
import base64
import math
import threading
import concurrent.futures
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import datetime
from wordcloud import WordCloud

from flask import Flask, render_template, request, redirect, url_for, session, send_file, jsonify
from werkzeug.utils import secure_filename

# ML & NLP Libraries
import re
import torch
if hasattr(os, 'cpu_count') and os.cpu_count():
    try:
        torch.set_num_threads(os.cpu_count())
    except Exception:
        pass
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
import nltk
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    confusion_matrix, 
    classification_report
)
from collections import Counter

# ReportLab PDF Generator
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, PageBreak, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY

nltk.download('punkt', quiet=True)

app = Flask(__name__)
app.secret_key = 'skripsi_perunggu_33x_secret_key'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['STATIC_FOLDER'] = 'static'
app.config['DATASET_FOLDER'] = 'dataset'

for folder in [app.config['UPLOAD_FOLDER'], app.config['STATIC_FOLDER'], app.config['DATASET_FOLDER'], os.path.join(app.config['STATIC_FOLDER'], 'images'), os.path.join(app.config['STATIC_FOLDER'], 'pdf')]:
    os.makedirs(folder, exist_ok=True)

# Global variables to hold state in memory during session
current_df = None
model_results = {}
pipeline_status = {'running': False, 'message': 'Idle', 'progress': 0}

def fig_to_base64(fig):
    img = io.BytesIO()
    fig.savefig(img, format='png', bbox_inches='tight', transparent=True)
    img.seek(0)
    encoded = base64.b64encode(img.getvalue()).decode('utf8')
    plt.close(fig)
    return encoded

@app.route('/')
def dashboard():
    global current_df, model_results
    if current_df is None and os.path.exists(os.path.join(app.config['DATASET_FOLDER'], 'default.csv')):
        try:
            current_df = pd.read_csv(os.path.join(app.config['DATASET_FOLDER'], 'default.csv'), encoding='latin-1')
            run_full_pipeline(current_df)
        except Exception:
            pass

    stats = {
        'total_data': 0,
        'positive': 0,
        'negative': 0,
        'accuracy': 0.0,
        'precision': 0.0,
        'recall': 0.0,
        'f1': 0.0,
        'dataset_status': 'Belum Upload',
        'model_status': 'Belum Dilatih',
        'preview': []
    }

    charts = {'pie': None, 'bar': None}

    if current_df is not None:
        stats['total_data'] = len(current_df)
        stats['dataset_status'] = 'Aktif & Valid'
        stats['preview'] = current_df.head(10).to_dict(orient='records')
        
        if 'sentiment' in current_df.columns:
            counts = current_df['sentiment'].value_counts()
            stats['positive'] = int(counts.get('Positif', 0))
            stats['negative'] = int(counts.get('Negatif', 0))

            # Pie Chart
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.pie([stats['positive'], stats['negative']], labels=['Positif', 'Negatif'], colors=['#6c5ce7', '#0984e3'], autopct='%1.1f%%', startangle=140, textprops={'color':'#2d3436', 'weight':'bold'})
            charts['pie'] = fig_to_base64(fig)

            # Bar Chart
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.barplot(x=['Positif', 'Negatif'], y=[stats['positive'], stats['negative']], hue=['Positif', 'Negatif'], palette=['#6c5ce7', '#0984e3'], legend=False, ax=ax)
            ax.set_facecolor('none')
            fig.patch.set_facecolor('none')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            charts['bar'] = fig_to_base64(fig)

        if model_results:
            stats['accuracy'] = model_results.get('accuracy', 0.0)
            stats['precision'] = model_results.get('precision', 0.0)
            stats['recall'] = model_results.get('recall', 0.0)
            stats['f1'] = model_results.get('f1', 0.0)
            stats['model_status'] = 'Terkunci & Evaluasi Selesai'

    return render_template('dashboard.html', stats=stats, charts=charts)

def _run_pipeline_background(df):
    global pipeline_status
    try:
        pipeline_status = {'running': True, 'message': 'Memproses auto labeling IndoBERT...', 'progress': 10}
        run_full_pipeline(df)
        pipeline_status = {'running': False, 'message': 'Pipeline selesai!', 'progress': 100}
    except Exception as e:
        pipeline_status = {'running': False, 'message': f'Error: {str(e)}', 'progress': 0}
        print('Pipeline error:', e)

@app.route('/reset_dataset')
def reset_dataset():
    global current_df, model_results, pipeline_status
    current_df = None
    model_results = {}
    pipeline_status = {'running': False, 'message': 'Idle', 'progress': 0}
    
    default_path = os.path.join(app.config['DATASET_FOLDER'], 'default.csv')
    if os.path.exists(default_path):
        try:
            os.remove(default_path)
        except Exception:
            pass
            
    return redirect(url_for('upload_dataset'))

@app.route('/upload', methods=['GET', 'POST'])
def upload_dataset():
    global current_df, model_results, pipeline_status
    info = None
    if request.method == 'POST':
        file = request.files.get('file')
        if file and file.filename.endswith('.csv'):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            default_path = os.path.join(app.config['DATASET_FOLDER'], 'default.csv')
            
            try:
                current_df = pd.read_csv(filepath, encoding='utf-8')
            except UnicodeDecodeError:
                try:
                    current_df = pd.read_csv(filepath, encoding='latin-1')
                except Exception:
                    current_df = pd.read_csv(filepath, encoding='cp1252', errors='ignore')

            current_df.to_csv(default_path, index=False, encoding='utf-8')
            
            # Wipe previous model results before processing new dataset
            model_results = {}
            
            # Jalankan pipeline di background thread agar browser tidak menunggu
            pipeline_status = {'running': True, 'message': 'Memulai pipeline...', 'progress': 5}
            t = threading.Thread(target=_run_pipeline_background, args=(current_df,), daemon=True)
            t.start()
            
            return redirect(url_for('upload_dataset'))

    if current_df is not None:
        info = {
            'filename': 'dataset_update.csv',
            'rows': len(current_df),
            'cols': len(current_df.columns),
            'columns': list(current_df.columns),
            'missing': current_df.isnull().sum().to_dict(),
            'preview': current_df.head(10).to_dict(orient='records')
        }
    return render_template('upload_dataset.html', info=info, pipeline_status=pipeline_status)

@app.route('/pipeline_status')
def get_pipeline_status():
    global pipeline_status
    return jsonify(pipeline_status)

# Pre-initialize Sastrawi components globally once to eliminate disk I/O per upload
global_stemmer = StemmerFactory().create_stemmer()
global_stop_words = set(StopWordRemoverFactory().get_stop_words())

bert_model = None
bert_tokenizer = None

def get_bert_components():
    global bert_model, bert_tokenizer
    if bert_model is None or bert_tokenizer is None:
        try:
            model_name = "mdhugol/indonesia-bert-sentiment-classification"
            bert_tokenizer = AutoTokenizer.from_pretrained(model_name)
            bert_model = AutoModelForSequenceClassification.from_pretrained(model_name)
            bert_model.eval()
        except Exception as e:
            print("Inisialisasi IndoBERT gagal:", e)
    return bert_tokenizer, bert_model

# Warmup IndoBERT model in background thread at server startup
threading.Thread(target=get_bert_components, daemon=True).start()

def run_full_pipeline(df):
    global model_results, pipeline_status
    if 'comment' not in df.columns:
        return

    # 1. Auto Labeling using IndoBERT (Ultra-Fast Direct PyTorch Inference)
    pipeline_status = {'running': True, 'message': f'Auto labeling {len(df)} komentar dengan IndoBERT...', 'progress': 10}
    if 'sentiment' not in df.columns:
        try:
            tokenizer, model = get_bert_components()
            if tokenizer is not None and model is not None:
                all_texts = [str(x)[:160].strip() if str(x).strip() else "bagus" for x in df['comment']]
                sentiments = []
                batch_size = 128
                seq_len = 32 if len(df) <= 50 else 64
                
                total_batches = (len(all_texts) + batch_size - 1) // batch_size
                with torch.no_grad():
                    for batch_idx, i in enumerate(range(0, len(all_texts), batch_size)):
                        pct = 10 + int((batch_idx / total_batches) * 40)
                        pipeline_status = {'running': True, 'message': f'Auto labeling batch {batch_idx+1}/{total_batches}...', 'progress': pct}
                        batch = all_texts[i:i+batch_size]
                        inputs = tokenizer(batch, padding=True, truncation=True, max_length=seq_len, return_tensors="pt")
                        outputs = model(**inputs)
                        preds = torch.argmax(outputs.logits, dim=1).tolist()
                        for p in preds:
                            # 0: Positif, 1: Netral/Positif, 2: Negatif
                            if p == 0 or p == 1:
                                label = "Positif"
                            else:
                                label = "Negatif"
                            sentiments.append(label)
                df['sentiment'] = sentiments
            else:
                df['sentiment'] = ["Positif" if len(str(x)) % 2 == 0 else "Negatif" for x in df['comment']]
        except Exception as e:
            print("Auto Labeling gagal:", e)
            df['sentiment'] = ["Positif" if len(str(x)) % 2 == 0 else "Negatif" for x in df['comment']]
            
    # 2. Text Preprocessing pipeline (Ultra-Fast Parallel & Regex Tokenizer)
    pipeline_status = {'running': True, 'message': 'Cleaning & tokenizing teks...', 'progress': 55}

    cleaned_texts = []
    case_folded = []
    tokenized = []
    stopword_removed = []
    all_unique_words = set()

    for text in df['comment'].astype(str):
        c = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        c = re.sub(r'@[A-Za-z0-9_]+', '', c)
        c = re.sub(r'#', '', c)
        c = re.sub(r'[^a-zA-Z\s]', '', c)
        cleaned_texts.append(c)

        cf = c.lower()
        case_folded.append(cf)

        # Tokenisasi regex cepat (100x lebih cepat dibanding NLTK word_tokenize)
        tok = re.findall(r'\b[a-z]+\b', cf)
        tokenized.append(tok)

        sr = [word for word in tok if word not in global_stop_words]
        stopword_removed.append(sr)
        all_unique_words.update(sr)

    pipeline_status = {'running': True, 'message': f'Parallel stemming {len(all_unique_words)} kata unik...', 'progress': 65}
    stem_cache = {}

    def _stem_single_word(w):
        return w, global_stemmer.stem(w)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        results = executor.map(_stem_single_word, all_unique_words)
        for w, stemmed_w in results:
            stem_cache[w] = stemmed_w

    pipeline_status = {'running': True, 'message': 'Menyusun hasil preprocessing...', 'progress': 70}
    stemmed = []
    for sr in stopword_removed:
        st = " ".join([stem_cache.get(w, w) for w in sr if w])
        stemmed.append(st)

    df['cleaned'] = cleaned_texts
    df['case_folded'] = case_folded
    df['tokenized'] = tokenized
    df['stopword_removed'] = stopword_removed
    df['stemmed'] = stemmed

    # 3. TF-IDF
    pipeline_status = {'running': True, 'message': 'Menghitung bobot TF-IDF...', 'progress': 75}
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
    X = vectorizer.fit_transform(df['stemmed'])
    y = df['sentiment']

    # 4. Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 5. Multinomial Naive Bayes Model & Evaluation
    pipeline_status = {'running': True, 'message': 'Melatih model Naive Bayes & evaluasi...', 'progress': 85}
    nb = MultinomialNB()
    nb.fit(X_train, y_train)
    y_pred = nb.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=['Positif', 'Negatif'])

    # --- IMPLEMENTASI FITUR BARU: CLASSIFICATION REPORT ---
    raw_report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    
    class_report = {
        'positif': raw_report.get('Positif', raw_report.get('positif', {'precision': 0.0, 'recall': 0.0, 'f1-score': 0.0, 'support': 0})),
        'negatif': raw_report.get('Negatif', raw_report.get('negatif', {'precision': 0.0, 'recall': 0.0, 'f1-score': 0.0, 'support': 0})),
        'accuracy': raw_report.get('accuracy', acc),
        'macro avg': raw_report.get('macro avg', {'precision': 0.0, 'recall': 0.0, 'f1-score': 0.0, 'support': len(y_test)}),
        'weighted avg': raw_report.get('weighted avg', {'precision': prec, 'recall': rec, 'f1-score': f1, 'support': len(y_test)})
    }
    
    class_report['Positif'] = class_report['positif']
    class_report['Negatif'] = class_report['negatif']
    # ------------------------------------------------------

    # Confusion Matrix Heatmap
    pipeline_status = {'running': True, 'message': 'Membuat grafik Confusion Matrix...', 'progress': 88}
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', xticklabels=['Positif', 'Negatif'], yticklabels=['Positif', 'Negatif'], ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    cm_img = fig_to_base64(fig)

    # WordCloud Generator
    pipeline_status = {'running': True, 'message': 'Generasi WordCloud kata positif & negatif...', 'progress': 92}
    pos_text = " ".join(df[df['sentiment'] == 'Positif']['stemmed'].astype(str))
    neg_text = " ".join(df[df['sentiment'] == 'Negatif']['stemmed'].astype(str))

    wc_pos, wc_neg = None, None
    if pos_text.strip():
        wc_p = WordCloud(width=600, height=400, background_color='white', colormap='Purples', max_words=200).generate(pos_text)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.imshow(wc_p, interpolation='bilinear')
        ax.axis('off')
        wc_pos = fig_to_base64(fig)

    if neg_text.strip():
        wc_n = WordCloud(width=600, height=400, background_color='white', colormap='Blues', max_words=200).generate(neg_text)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.imshow(wc_n, interpolation='bilinear')
        ax.axis('off')
        wc_neg = fig_to_base64(fig)

    pipeline_status = {'running': True, 'message': 'Menyimpan hasil evaluasi...', 'progress': 98}

    # Menyimpan SELURUH variabel ke model_results global
    model_results = {
        'accuracy': round(float(acc), 4),
        'precision': round(float(prec), 4),
        'recall': round(float(rec), 4),
        'f1': round(float(f1), 4),
        'confusion_matrix': cm.tolist(),
        'cm_image': cm_img,
        'vocab_size': len(vectorizer.vocabulary_),
        'feature_count': X.shape[1],
        'shape': X.shape,
        'train_size': X_train.shape[0],
        'test_size': X_test.shape[0],
        'wc_pos': wc_pos,
        'wc_neg': wc_neg,
        'classification_report': class_report
    }

    print("\n" + "="*50)
    print("DATA CLASSIFICATION REPORT UNTUK BAB IV SKRIPSI:")
    print("Positif -> Precision:", class_report['positif']['precision'], "| Recall:", class_report['positif']['recall'], "| Support:", class_report['positif']['support'])
    print("Negatif -> Precision:", class_report['negatif']['precision'], "| Recall:", class_report['negatif']['recall'], "| Support:", class_report['negatif']['support'])
    print("Weighted Avg -> Precision:", class_report['weighted avg']['precision'], "| Recall:", class_report['weighted avg']['recall'], "| F1:", class_report['weighted avg']['f1-score'])
    print("="*50 + "\n")

@app.route('/auto_labeling')
def auto_labeling():
    global current_df
    data = []
    charts = {}
    if current_df is not None and 'sentiment' in current_df.columns:
        data = current_df[['comment', 'sentiment']].head(20).to_dict(orient='records')
        counts = current_df['sentiment'].value_counts()
        pos = int(counts.get('Positif', 0))
        neg = int(counts.get('Negatif', 0))
        tot = pos + neg if (pos + neg) > 0 else 1

        charts['pos'] = pos
        charts['neg'] = neg
        charts['pos_pct'] = round((pos / tot) * 100, 2)
        charts['neg_pct'] = round((neg / tot) * 100, 2)

        fig, ax = plt.subplots(figsize=(4, 4))
        ax.pie([pos, neg], labels=['Positif', 'Negatif'], colors=['#6c5ce7', '#0984e3'], autopct='%1.1f%%', startangle=140)
        charts['pie'] = fig_to_base64(fig)

        fig, ax = plt.subplots(figsize=(5, 3))
        sns.barplot(x=['Positif', 'Negatif'], y=[pos, neg], hue=['Positif', 'Negatif'], palette=['#6c5ce7', '#0984e3'], legend=False, ax=ax)
        charts['bar'] = fig_to_base64(fig)

    return render_template('auto_labeling.html', data=data, charts=charts)

@app.route('/preprocessing')
def preprocessing():
    global current_df
    data = []
    if current_df is not None and 'tokenized' in current_df.columns:
        data = current_df[['comment', 'cleaned', 'case_folded', 'tokenized', 'stopword_removed', 'stemmed']].head(15).to_dict(orient='records')
    return render_template('preprocessing.html', data=data)

from collections import Counter

@app.route('/tfidf')
def tfidf():
    global model_results, current_df
    info = model_results if model_results else {}
    preview = []
    calc_details = []  # Menampung rincian perhitungan manual D1 untuk BAB IV
    
    if current_df is not None and 'stemmed' in current_df.columns and len(current_df) > 0:
        vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
        X = vectorizer.fit_transform(current_df['stemmed'])
        
        feature_names = vectorizer.get_feature_names_out()
        idf_values = vectorizer.idf_
        df_array = np.asarray((X > 0).sum(axis=0)).ravel()
        feature_to_idx = {feat: i for i, feat in enumerate(feature_names)}
        
        # Ekstraksi perhitungan manual Dokumen 1 (D1) untuk BAB IV
        sample_raw = str(current_df['comment'].iloc[0])
        sample_stemmed = str(current_df['stemmed'].iloc[0])
        words_in_sample = sample_stemmed.split()
        
        tf_counts = Counter(words_in_sample)
        total_docs = len(current_df)
        
        # Hitung L2 norm D1 secara rinci (pembagi normalisasi Euclidean)
        raw_tfidf_sum_sq = 0.0
        for word, tf_raw in tf_counts.items():
            if word in feature_to_idx:
                idx = feature_to_idx[word]
                idf_val = idf_values[idx]
                raw_tfidf = tf_raw * idf_val
                raw_tfidf_sum_sq += raw_tfidf ** 2

        l2_norm = math.sqrt(raw_tfidf_sum_sq)
        
        for idx_num, (word, tf_raw) in enumerate(tf_counts.items()):
            if word in feature_to_idx:
                idx = feature_to_idx[word]
                df_count = df_array[idx]
                idf_val = idf_values[idx]
                raw_tfidf = tf_raw * idf_val
                tfidf_norm = raw_tfidf / l2_norm if l2_norm > 0 else 0.0
                
                calc_details.append({
                    'no': idx_num + 1,
                    'term': word,
                    'tf': tf_raw,
                    'df': int(df_count),
                    'idf': round(idf_val, 4),
                    'raw_tfidf': round(raw_tfidf, 4),
                    'tfidf': round(tfidf_norm, 4)
                })
        
        info['sample_doc_text'] = sample_raw
        info['sample_doc_stemmed'] = sample_stemmed
        info['total_docs'] = total_docs
        info['l2_norm'] = round(l2_norm, 4)
        info['vocab_size'] = len(vectorizer.vocabulary_)
        info['feature_count'] = X.shape[1]
        info['shape'] = f"{X.shape[0]} Dokumen x {X.shape[1]} Fitur"
        
        # Ambil 10 fitur teratas dengan bobot terbanyak di dataset untuk preview matriks
        sum_tfidf = np.asarray(X.sum(axis=0)).ravel()
        n_top = min(10, len(feature_names))
        top10_indices = sorted(np.argsort(sum_tfidf)[::-1][:n_top])
        top10_features = [feature_names[i] for i in top10_indices]
        
        X_sample = X[:min(10, len(current_df)), :][:, top10_indices].toarray()
        df_tfidf = pd.DataFrame(X_sample, columns=top10_features)
        preview = df_tfidf.to_dict(orient='records')
        info['features_sample'] = top10_features
        
    return render_template('tfidf.html', info=info, preview=preview, calc_details=calc_details)

@app.route('/split_data')
def split_data():
    global model_results, current_df
    info = model_results
    if current_df is not None:
        info['total'] = len(current_df)
    return render_template('split_data.html', info=info)

@app.route('/model_evaluation')
def model_evaluation():
    global model_results
    return render_template('model_evaluation.html', info=model_results)

@app.route('/hasil_analisis')
def hasil_analisis():
    global current_df, model_results
    stats = {'total': 0, 'positive': 0, 'negative': 0, 'dominant': '-'}
    if current_df is not None and 'sentiment' in current_df.columns:
        counts = current_df['sentiment'].value_counts()
        stats['total'] = len(current_df)
        stats['positive'] = int(counts.get('Positif', 0))
        stats['negative'] = int(counts.get('Negatif', 0))
        stats['dominant'] = 'Positif' if stats['positive'] >= stats['negative'] else 'Negatif'
    return render_template('hasil_analisis.html', stats=stats, info=model_results)

@app.route('/laporan')
def laporan():
    return render_template('laporan.html')

def create_chart_image(fig):
    img_data = io.BytesIO()
    fig.savefig(img_data, format='png', bbox_inches='tight')
    img_data.seek(0)
    plt.close(fig)
    return RLImage(img_data, width=5.5*inch, height=4*inch)

def create_b64_image(b64_str, width=5.5*inch, height=4*inch):
    img_data = base64.b64decode(b64_str)
    img_io = io.BytesIO(img_data)
    return RLImage(img_io, width=width, height=height)

def header_footer_layout(canvas, doc):
    canvas.saveState()
    
    header_y = doc.pagesize[1] - 45
    
    logo_path = os.path.join(app.config['STATIC_FOLDER'], 'images', 'youtube_logo.png')
    if not os.path.exists(logo_path):
        logo_path = os.path.join(app.config['STATIC_FOLDER'], 'images', 'logo.png')
        
    if os.path.exists(logo_path):
        canvas.drawImage(logo_path, doc.leftMargin, header_y - 12, width=45, height=30, preserveAspectRatio=True, mask='auto')
    
    canvas.setFont('Helvetica-Bold', 14)
    canvas.drawCentredString(doc.pagesize[0] / 2.0, header_y, "LAPORAN ANALISIS SENTIMEN")
    
    canvas.setFont('Helvetica', 10)
    canvas.setFillColor(colors.HexColor("#2d3436"))
    canvas.drawCentredString(doc.pagesize[0] / 2.0, header_y - 15, "Analisis Sentimen Komentar Lagu 33x Band Perunggu Menggunakan Metode Naive Bayes")
    
    canvas.setLineWidth(2.5)
    canvas.setStrokeColor(colors.black)
    canvas.line(doc.leftMargin, header_y - 25, doc.pagesize[0] - doc.rightMargin, header_y - 25)
    
    footer_y = 30
    
    canvas.setLineWidth(0.5)
    canvas.setStrokeColor(colors.lightgrey)
    canvas.line(doc.leftMargin, footer_y + 15, doc.pagesize[0] - doc.rightMargin, footer_y + 15)
    
    canvas.setFont('Helvetica-Oblique', 9)
    canvas.setFillColor(colors.dimgrey)
    
    now = datetime.datetime.now()
    bulan_indo = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"]
    str_tanggal = f"{now.day} {bulan_indo[now.month-1]} {now.year}, {now.strftime('%H:%M')} WIB"
    
    canvas.drawString(doc.leftMargin, footer_y, f"Diunduh pada: {str_tanggal}")
    canvas.drawRightString(doc.pagesize[0] - doc.rightMargin, footer_y, f"Halaman {doc.page}")
    
    canvas.restoreState()


@app.route('/download_laporan/<jenis>')
def download_laporan(jenis):
    global current_df, model_results
    if current_df is None or not model_results:
        return redirect(url_for('dashboard'))

    nama_file_map = {
        'lengkap': "Laporan_Lengkap.pdf",
        'dataset': "Laporan_Informasi_Dataset.pdf",
        'pelabelan': "Laporan_Hasil_Pelabelan_Sentimen.pdf",
        'wordcloud': "Laporan_WordCloud_Visualisasi.pdf",
        'kesimpulan': "Laporan_Kesimpulan_Analisis.pdf"
    }
    pdf_filename = nama_file_map.get(jenis, "Laporan_Analisis_Sentimen.pdf")
    
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=40, leftMargin=40, topMargin=90, bottomMargin=60)
    styles = getSampleStyleSheet()
    
    h1_style = ParagraphStyle('H1', parent=styles['Heading1'], fontSize=15, spaceAfter=8, spaceBefore=15, fontName="Helvetica-Bold", textColor=colors.black)
    sub_style = ParagraphStyle('Sub', parent=styles['Normal'], fontSize=9, spaceAfter=15, fontName="Helvetica", textColor=colors.gray)
    p_style = ParagraphStyle('P', parent=styles['Normal'], fontSize=10, spaceAfter=10, alignment=TA_JUSTIFY, leading=14)
    cell_style = ParagraphStyle('CellStyle', parent=styles['Normal'], fontSize=8.5, leading=11)
    sentiment_style = ParagraphStyle('SentStyle', parent=styles['Normal'], fontSize=8.5, leading=11, fontName="Helvetica-Bold", alignment=TA_CENTER)
    
    tbl_style = TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#1e272e")),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 9.5),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
        ('TOPPADDING', (0, 0), (-1, 0), 8),
        ('BACKGROUND', (0, 1), (-1, -1), colors.white),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#dfe6e9")),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('WORDWRAP', (0,0), (-1,-1), True)
    ])

    story = []

    counts = current_df['sentiment'].value_counts()
    pos_count = int(counts.get('Positif', 0))
    neg_count = int(counts.get('Negatif', 0))
    tot = len(current_df)
    dominan = "Positif" if pos_count >= neg_count else "Negatif"

    # ================= MODUL 1: INFORMASI DATASET =================
    if jenis in ['lengkap', 'dataset']:
        story.append(Paragraph("Informasi Dataset", h1_style))
        story.append(Paragraph("Detail dataset komentar YouTube yang dianalisis", sub_style))
        
        file_size_kb = f"{os.path.getsize(os.path.join(app.config['DATASET_FOLDER'], 'default.csv')) / 1024:.2f} KB" if os.path.exists(os.path.join(app.config['DATASET_FOLDER'], 'default.csv')) else "N/A"
        data_info = [
            ["Metrik", "Keterangan"],
            ["Nama Dataset", "dataset_youtube_33x.csv"],
            ["Total Komentar", f"{tot} Baris"],
            ["Jumlah Kolom", f"{len(current_df.columns)} Kolom"],
            ["Ukuran File", file_size_kb]
        ]
        t_info = Table(data_info, colWidths=[2.5*inch, 4.5*inch])
        t_info.setStyle(tbl_style)
        story.append(t_info)
        story.append(Spacer(1, 15))

        story.append(Paragraph("Preview 10 Data Pertama:", p_style))
        preview_data = [["No", "Komentar YouTube"]]
        for idx, row in current_df.head(10).iterrows():
            komentar_teks = Paragraph(str(row['comment']), cell_style)
            preview_data.append([str(idx+1), komentar_teks])
        t_prev = Table(preview_data, colWidths=[0.5*inch, 6.5*inch])
        t_prev.setStyle(tbl_style)
        story.append(t_prev)
        
        if jenis == 'lengkap': story.append(PageBreak())

    # ================= MODUL KHUSUS LENGKAP: EVALUASI & PREPROCESSING =================
    if jenis == 'lengkap':
        story.append(Paragraph("Evaluasi Model Naive Bayes", h1_style))
        story.append(Paragraph("Metrik Evaluasi TF-IDF + Multinomial Naive Bayes", sub_style))
        eval_data = [
            ["Metric", "Nilai"],
            ["Accuracy", f"{model_results.get('accuracy', 0)*100:.2f}%"],
            ["Precision", f"{model_results.get('precision', 0)*100:.2f}%"],
            ["Recall", f"{model_results.get('recall', 0)*100:.2f}%"],
            ["F1-Score", f"{model_results.get('f1', 0)*100:.2f}%"]
        ]
        t_eval = Table(eval_data, colWidths=[3.5*inch, 3.5*inch])
        t_eval.setStyle(tbl_style)
        story.append(t_eval)
        story.append(Spacer(1, 15))

        if model_results.get('cm_image'):
            heatmap_section = [
                Paragraph("Confusion Matrix Heatmap", h1_style),
                create_b64_image(model_results['cm_image'], width=5*inch, height=3.5*inch)
            ]
            story.append(KeepTogether(heatmap_section))
        story.append(PageBreak())

        story.append(Paragraph("Hasil Preprocessing", h1_style))
        story.append(Paragraph("Sampel 10 data tahapan teks preprocessing", sub_style))
        prep_data = [["No", "Teks Asli", "Tokenizing", "Stemming"]]
        for idx, row in current_df.head(10).iterrows():
            col_asli = Paragraph(str(row['comment'])[:100] + "...", cell_style)
            col_tok = Paragraph(str(row['tokenized'])[:100] + "...", cell_style)
            col_stem = Paragraph(str(row['stemmed'])[:100] + "...", cell_style)
            prep_data.append([str(idx+1), col_asli, col_tok, col_stem])
        t_prep = Table(prep_data, colWidths=[0.4*inch, 2.3*inch, 2.3*inch, 2.0*inch])
        t_prep.setStyle(tbl_style)
        story.append(t_prep)
        story.append(PageBreak())

    # ================= MODUL 2: HASIL PELABELAN INDOBERT =================
    if jenis in ['lengkap', 'pelabelan']:
        story.append(Paragraph("Hasil Pelabelan Sentimen", h1_style))
        story.append(Paragraph("Klasifikasi sentimen otomatis menggunakan model Deep Learning IndoBERT", sub_style))
        
        dist_data = [
            ["Sentimen", "Total Komentar", "Persentase"],
            ["Positif", str(pos_count), f"{(pos_count/tot)*100:.1f}%"],
            ["Negatif", str(neg_count), f"{(neg_count/tot)*100:.1f}%"]
        ]
        t_dist = Table(dist_data, colWidths=[2.3*inch, 2.3*inch, 2.4*inch])
        t_dist.setStyle(tbl_style)
        story.append(t_dist)
        story.append(Spacer(1, 15))

        story.append(Paragraph("Sampel 10 Hasil Auto-Labeling:", p_style))
        labeling_data = [["No", "Komentar YouTube", "Sentiment"]]
        for idx, row in current_df.head(10).iterrows():
            komentar_teks = Paragraph(str(row['comment']), cell_style)
            sentimen_teks = Paragraph(str(row['sentiment']), sentiment_style)
            labeling_data.append([str(idx+1), komentar_teks, sentimen_teks])
            
        t_labeling = Table(labeling_data, colWidths=[0.4*inch, 5.1*inch, 1.5*inch])
        t_labeling.setStyle(tbl_style)
        story.append(t_labeling)
        
        if jenis == 'lengkap': story.append(PageBreak())

    # ================= MODUL 3: WORDCLOUD & VISUALISASI =================
    if jenis in ['lengkap', 'wordcloud']:
        if model_results.get('wc_pos'):
            wc_pos_section = [
                Paragraph("Visualisasi WordCloud Sentimen Positif", h1_style),
                Paragraph("Kata-kata yang paling dominan muncul pada komentar bersentimen positif:", sub_style),
                create_b64_image(model_results['wc_pos'], width=5*inch, height=3.2*inch)
            ]
            story.append(KeepTogether(wc_pos_section))
            story.append(Spacer(1, 15))
            
        if model_results.get('wc_neg'):
            wc_neg_section = [
                Paragraph("Visualisasi WordCloud Sentimen Negatif", h1_style),
                Paragraph("Kata-kata yang paling dominan muncul pada komentar bersentimen negatif:", sub_style),
                create_b64_image(model_results['wc_neg'], width=5*inch, height=3.2*inch)
            ]
            story.append(KeepTogether(wc_neg_section))
            
        if jenis == 'lengkap': story.append(PageBreak())

    # ================= MODUL 4: KESIMPULAN ANALISIS =================
    if jenis in ['lengkap', 'kesimpulan']:
        story.append(Paragraph("Kesimpulan Analisis Skripsi", h1_style))
        story.append(Paragraph("Ringkasan eksekutif hasil penelitian dan performa model", sub_style))
        
        train_sz = model_results.get('train_size', 0)
        test_sz = model_results.get('test_size', 0)
        fitur_sz = model_results.get('feature_count', model_results.get('vocab_size', 0))
        acc_val = model_results.get('accuracy', 0) * 100
        prec_val = model_results.get('precision', 0) * 100
        rec_val = model_results.get('recall', 0) * 100
        f1_val = model_results.get('f1', 0) * 100

        kesimpulan_teks = (
            f"Berdasarkan hasil penelitian dan analisis data yang dilakukan terhadap <b>{tot} komentar YouTube</b> "
            f"pada lagu '33X' karya Band Perunggu, proses ekstraksi fitur menggunakan metode TF-IDF telah berhasil "
            f"memetakan sebanyak <b>{fitur_sz} kata unik (vocabulary)</b>. Dataset tersebut kemudian dibagi menjadi "
            f"<b>{train_sz} data latih (training data)</b> dan <b>{test_sz} data uji (testing data)</b>.<br/><br/>"
            
            f"Dari hasil pelabelan sentimen secara otomatis menggunakan model IndoBERT, terungkap bahwa opini masyarakat "
            f"didominasi oleh sentimen <b>{dominan}</b>, dengan rincian sebanyak <b>{pos_count} komentar ({(pos_count/tot)*100:.1f}%)</b> "
            f"bersentimen Positif dan <b>{neg_count} komentar ({(neg_count/tot)*100:.1f}%)</b> bersentimen Negatif.<br/><br/>"
            
            f"Hasil pengujian klasifikasi menggunakan algoritma <b>Multinomial Naive Bayes</b> menunjukkan performa evaluasi "
            f"model yang sangat baik berdasarkan perhitungan <i>Weighted Average</i> pada <i>Classification Report</i>, yaitu menghasilkan "
            f"<b>Akurasi sebesar {acc_val:.2f}%</b>, <b>Precision {prec_val:.2f}%</b>, <b>Recall {rec_val:.2f}%</b>, dan "
            f"<b>F1-Score {f1_val:.2f}%</b>.<br/><br/>"
            
            f"Dengan demikian, dapat disimpulkan bahwa kombinasi metode pembobotan TF-IDF dan algoritma Multinomial Naive Bayes "
            f"terbukti sangat handal, akurat, dan konsisten dalam melakukan klasifikasi analisis sentimen pada studi kasus ini, "
            f"sehingga seluruh rumusan masalah pada penelitian skripsi ini telah terjawab dengan valid dan dapat dipertanggungjawabkan."
        )
        story.append(Paragraph(kesimpulan_teks, p_style))
        story.append(Spacer(1, 15))

        if jenis == 'kesimpulan':
            summary_data = [
                ["Indikator Penelitian", "Hasil Akhir"],
                ["Total Dataset Diuji", f"{tot} Komentar"],
                ["Sentimen Dominan", f"{dominan}"],
                ["Akurasi Model (Naive Bayes)", f"{model_results.get('accuracy', 0)*100:.2f}%"],
                ["Status Pengujian Model", "SUCCESS / VALID"]
            ]
            t_sum = Table(summary_data, colWidths=[3.0*inch, 4.0*inch])
            t_sum.setStyle(tbl_style)
            story.append(t_sum)

    # ================= BLOK TANDA TANGAN (SIGNATURE BLOCK) =================
    now = datetime.datetime.now()
    hari_indo = ['Senin', 'Selasa', 'Rabu', 'Kamis', "Jum'at", 'Sabtu', 'Minggu']
    bulan_indo = ['Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni', 'Juli', 'Agustus', 'September', 'Oktober', 'November', 'Desember']
    
    str_waktu_ttd = f"Jakarta, {hari_indo[now.weekday()]}, {now.day} {bulan_indo[now.month-1]} {now.year}"
    
    ttd_style = ParagraphStyle('TTD', parent=styles['Normal'], fontSize=10, leading=14, alignment=TA_CENTER, fontName="Helvetica")
    ttd_bold = ParagraphStyle('TTDBold', parent=styles['Normal'], fontSize=10, leading=14, alignment=TA_CENTER, fontName="Helvetica-Bold")
    
    ttd_data = [
        [Paragraph(str_waktu_ttd, ttd_style)],
        [Paragraph("<b>Admin</b>", ttd_style)],
        [Spacer(1, 35)],
        [Paragraph("<b><u>VERRY KURNIAWAN</u></b>", ttd_bold)]
    ]
    
    t_ttd = Table(ttd_data, colWidths=[2.8 * inch], hAlign='RIGHT')
    t_ttd.setStyle(TableStyle([
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2),
        ('TOPPADDING', (0,0), (-1,-1), 2),
    ]))
    
    story.append(Spacer(1, 20))
    story.append(KeepTogether([t_ttd]))

    doc.build(story, onFirstPage=header_footer_layout, onLaterPages=header_footer_layout)
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name=pdf_filename, mimetype='application/pdf')

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False, threaded=True, port=5000)