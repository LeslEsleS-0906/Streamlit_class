"""Five Guys - Streamlit version of the team Shiny app (app.R).

Run:  py -m streamlit run app.py

Folder layout (same as the R app, next to this file):
    shoes/                 0001.png ... 2000.png (64x64 catalogue photos)
    shoes_meta.csv         columns: id, category
    selfcheck/             selfcheck_01.png ... + labels.csv (columns: photo, category)
    our_shoes.csv          columns: filename, member, category
    www/our_shoes/         team shoe photos
    www/five_guys_logo.png team logo
    data1.py               Data 1 tab (to be ported from data1_module.R)
"""

import io
import os
from collections import Counter

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps
from plotly.subplots import make_subplots

st.set_page_config(page_title="Five Guys", layout="wide")

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
SHOE_DIR = "shoes"
META_FILE = "shoes_meta.csv"
MODEL_FILE = "pca_model.npz"  # replaces pca_model.rds (R format can't be read in Python)
SELFCHECK_DIR = "selfcheck"
OUR_SHOES_FILE = "our_shoes.csv"
OUR_SHOES_DIR = os.path.join("www", "our_shoes")
LOGO_FILE = os.path.join("www", "five_guys_logo.png")
N_PC = 100


# ---------------------------------------------------------------------
# Image helpers  (R: read_shoe, prep_photo)
# ---------------------------------------------------------------------
def read_shoe(path):
    """Catalogue photo -> gray vector of length 4096."""
    img = Image.open(path).convert("L")
    if img.size != (64, 64):
        img = img.resize((64, 64), Image.LANCZOS)
    return np.asarray(img, dtype=float).ravel()


def prep_photo(src):
    """Any new photo -> adjusted to look like a catalogue photo (64x64 gray, white background)."""
    if hasattr(src, "getvalue"):  # Streamlit UploadedFile
        src = io.BytesIO(src.getvalue())
    img = Image.open(src)
    img = ImageOps.exif_transpose(img)  # image_orient
    img = img.convert("RGBA")
    background = Image.new("RGBA", img.size, (255, 255, 255, 255))
    img = Image.alpha_composite(background, img).convert("L")  # flatten on white + gray
    img = ImageOps.contain(img, (64, 64), Image.LANCZOS)  # image_resize("64x64")
    canvas = Image.new("L", (64, 64), 255)  # image_extent("64x64", white)
    canvas.paste(img, ((64 - img.width) // 2, (64 - img.height) // 2))
    return np.asarray(canvas, dtype=float).ravel()


# ---------------------------------------------------------------------
# PCA model  (R: build_model, readRDS / saveRDS)
# ---------------------------------------------------------------------
def build_model(n_pc=N_PC):
    meta = pd.read_csv(META_FILE).sort_values("id").reset_index(drop=True)
    files = [os.path.join(SHOE_DIR, f"{i:04d}.png") for i in meta["id"]]
    X = np.stack([read_shoe(f) for f in files])
    x_bar = X.mean(axis=0)
    Xc = X - x_bar
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    V = Vt[:n_pc].T  # 4096 x n_pc  (rotation)
    return {
        "x_bar": x_bar,
        "V": V,
        "Z": Xc @ V,  # scores
        "var_explained": S**2 / np.sum(S**2),
        "id": meta["id"].to_numpy(),
        "category": meta["category"].to_numpy().astype(str),
    }


@st.cache_resource(show_spinner="Building the PCA model (first run only)...")
def load_model():
    if os.path.exists(MODEL_FILE):
        with np.load(MODEL_FILE) as d:
            return {k: d[k] for k in d.files}
    model = build_model()
    np.savez(MODEL_FILE, **model)
    return model


@st.cache_data
def load_labels():
    path = os.path.join(SELFCHECK_DIR, "labels.csv")
    if os.path.exists(path):
        return pd.read_csv(path, dtype=str)
    return pd.DataFrame(columns=["photo", "category"])


def project(x, model, K):
    """Scores of photo x on the first K PCs."""
    return model["V"][:, :K].T @ (x - model["x_bar"])


def vote(cats):
    counts = Counter(cats)
    top = max(counts.values())
    winners = {c for c, n in counts.items() if n == top}
    return next(c for c in cats if c in winners)  # ties -> the closest one wins


def search_shoe(x, model, K, exclude_id=None, n_top=5):
    z = project(x, model, K)
    ZK = model["Z"][:, :K]
    d = np.sqrt(((ZK - z) ** 2).sum(axis=1))
    if exclude_id is not None:
        d[model["id"] == exclude_id] = np.inf
    top = np.argsort(d, kind="stable")[:n_top]
    top5 = pd.DataFrame(
        {
            "rank": np.arange(1, len(top) + 1),
            "id": model["id"][top],
            "category": model["category"][top],
            "distance": np.round(d[top], 1),
        }
    )
    return {
        "scores": z,
        "best_id": int(top5["id"].iloc[0]),
        "top5": top5,
        "prediction": vote(list(top5["category"])),
    }


def rebuild(z, model):
    K = len(z)
    return model["x_bar"] + model["V"][:, :K] @ z


# ---------------------------------------------------------------------
# Plot helpers  (R: plot_shoe)
# ---------------------------------------------------------------------
def shoe_fig(items, rows=1, cols=None, height=300):
    """items: list of (vector, title, kind) with kind 'photo' or 'diff'."""
    cols = cols or len(items)
    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=[t for _, t, _ in items],
        horizontal_spacing=0.02,
        vertical_spacing=0.12,
    )
    for i, (v, _title, kind) in enumerate(items):
        r, c = divmod(i, cols)
        m = np.asarray(v, dtype=float).reshape(64, 64)
        if kind == "photo":
            heat = go.Heatmap(
                z=np.clip(m, 0, 255), zmin=0, zmax=255,
                colorscale=[[0, "black"], [1, "white"]],
                showscale=False, hoverinfo="skip",
            )
        else:
            lim = max(float(np.abs(m).max()), 1e-9)
            heat = go.Heatmap(
                z=m, zmin=-lim, zmax=lim, colorscale="RdBu_r",
                showscale=False, hoverinfo="skip",
            )
        fig.add_trace(heat, row=r + 1, col=c + 1)
        xname = "x" if i == 0 else f"x{i + 1}"
        fig.update_xaxes(visible=False, constrain="domain", row=r + 1, col=c + 1)
        fig.update_yaxes(
            visible=False, autorange="reversed", scaleanchor=xname,
            scaleratio=1, constrain="domain", row=r + 1, col=c + 1,
        )
    fig.update_annotations(font_size=13)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=60, b=10))
    return fig


def show_fig(fig, key):
    st.plotly_chart(fig, config={"displayModeBar": False}, key=key)


def show_prediction(r, truth):
    votes = Counter(r["top5"]["category"]).most_common()
    vote_text = ", ".join(f"{c} ({n})" for c, n in votes)
    with st.container(border=True):
        st.markdown(f"#### Predicted category: {r['prediction']}")
        st.write(f"Votes among the top 5: {vote_text}")
        if truth is None:
            st.markdown(":gray[**True category unknown, so we cannot check it.**]")
        elif r["prediction"] == truth:
            st.markdown(f":green[**\u2714 Right: the true category is {truth}**]")
        else:
            st.markdown(f":red[**\u2718 Wrong: the true category is {truth}**]")


# ---------------------------------------------------------------------
# Our Shoes data  (R: load_our_shoes)
# ---------------------------------------------------------------------
def load_our_shoes():
    cols = ["filename", "member", "category"]
    if not os.path.exists(OUR_SHOES_FILE):
        d = pd.DataFrame(columns=cols)
    else:
        d = pd.read_csv(OUR_SHOES_FILE, dtype=str)
        if not all(c in d.columns for c in cols):
            raise ValueError("our_shoes.csv must contain columns: filename, member, category")
        d = d.dropna(subset=cols)[cols].reset_index(drop=True)
    d["exists"] = [os.path.exists(os.path.join(OUR_SHOES_DIR, f)) for f in d["filename"]]
    return d


# ---------------------------------------------------------------------
# Load model, then draw the page
# ---------------------------------------------------------------------
try:
    model = load_model()
except FileNotFoundError as e:
    st.error(
        f"File not found: {e.filename}. Put the app files (shoes/, shoes_meta.csv, ...) "
        "in the same folder as app.py."
    )
    st.stop()

labels = load_labels()
max_pc = model["V"].shape[1]

head_logo, head_title = st.columns([1, 8], vertical_alignment="center")
with head_logo:
    if os.path.exists(LOGO_FILE):
        st.image(LOGO_FILE, width=120)
with head_title:
    st.title("Five Guys")

tab_search, tab_pca, tab_ours, tab_data1, tab_ai = st.tabs(
    ["Shoe Search", "Explain PCA", "Our Shoes", "Data 1", "AI"]
)

# ======================= Shoe Search =================================
with tab_search:
    left, right = st.columns([4, 8])

    with left:
        src = st.radio("Photo", ["Catalogue", "Self-check", "Upload"], horizontal=True)
        cat_id = sc_file = upload = None
        if src == "Catalogue":
            cat_id = st.number_input("Catalogue id", min_value=1, max_value=2000, value=1, step=1)
        elif src == "Self-check":
            sc_file = st.selectbox("Self-check photo", [f"selfcheck_{i:02d}.png" for i in range(1, 5)])
        else:
            upload = st.file_uploader("Upload", type=["jpg", "jpeg", "png"])
        K_input = st.slider("Number of PCs (K)", 1, 100, 20)

    K = min(K_input, max_pc)  # never more PCs than the model has


    # picked(): which photo are we searching with?
    def get_picked():
        if src == "Catalogue":
            cid = int(cat_id)
            if cid not in set(model["id"].tolist()):
                return None, "Catalogue id must be a whole number from 1 to 2000."
            path = os.path.join(SHOE_DIR, f"{cid:04d}.png")
            return {
                "x": read_shoe(path),
                "exclude_id": cid,
                "true": str(model["category"][model["id"] == cid][0]),
            }, None
        if src == "Self-check":
            truth = labels.loc[labels["photo"] == sc_file, "category"]
            return {
                "x": prep_photo(os.path.join(SELFCHECK_DIR, sc_file)),
                "exclude_id": None,
                "true": truth.iloc[0] if len(truth) == 1 else None,
            }, None
        if upload is None:
            return None, "Upload a JPG or PNG photo to start."
        try:
            x = prep_photo(upload)
        except Exception:
            return None, "Could not read this file. Please upload a JPG or PNG photo."
        return {"x": x, "exclude_id": None, "true": None}, None


    picked, picked_err = get_picked()
    res = None
    if picked is not None:
        res = search_shoe(picked["x"], model, K, exclude_id=picked["exclude_id"])

    with right:
        st.subheader("Shoe Search Results")
        if picked is None:
            st.info(picked_err)
        else:
            best = res["top5"]
            best_x = read_shoe(os.path.join(SHOE_DIR, f"{res['best_id']:04d}.png"))
            fig = shoe_fig(
                [
                    (picked["x"], "Your photo", "photo"),
                    (best_x, f"Best match: id {res['best_id']}<br>({best['category'].iloc[0]})", "photo"),
                    (model["x_bar"], "Average shoe", "photo"),
                    (rebuild(res["scores"], model), f"Rebuilt with K = {len(res['scores'])} PCs", "photo"),
                ],
                height=300,
            )
            show_fig(fig, "best_plot")

            c1, c2 = st.columns([7, 5])
            with c1:
                st.markdown("#### Top 5 Matches")
                st.dataframe(res["top5"], hide_index=True)
            with c2:
                st.markdown("#### Prediction")
                show_prediction(res, picked["true"])

# ======================= Explain PCA =================================
with tab_pca:
    st.write("For the photo chosen in Shoe Search, show how PCA finds the match.")
    if picked is None:
        st.info(picked_err)
    else:
        x_sel = picked["x"]

        st.markdown("#### Step 1. Average shoe")
        st.write("x̅, the mean of the 2,000 photos.")
        show_fig(shoe_fig([(model["x_bar"], "Average Shoe", "photo")], height=300), "avg_shoe")

        st.markdown("#### Step 2. Photo − average")
        st.write("x − x̅, where the photo is brighter or darker than the average shoe.")
        show_fig(
            shoe_fig([(x_sel - model["x_bar"], "Photo - Average Shoe", "diff")], height=300),
            "photo_diff",
        )

        st.markdown("#### Step 3. Score map")
        st.write("All catalogue photos on PC1 and PC2, colored by category, with your photo marked.")
        if max_pc >= 2:
            z2 = project(x_sel, model, 2)
            fig = go.Figure()
            for cat in sorted(set(model["category"].tolist())):
                mask = model["category"] == cat
                fig.add_trace(
                    go.Scatter(
                        x=model["Z"][mask, 0], y=model["Z"][mask, 1],
                        mode="markers", name=cat, marker=dict(size=6, opacity=0.8),
                    )
                )
            fig.add_trace(
                go.Scatter(
                    x=[z2[0]], y=[z2[1]], mode="markers+text", name="Selected shoe",
                    text=["Selected shoe"], textposition="top center",
                    marker=dict(symbol="star", size=18, color="purple"),
                )
            )
            fig.update_layout(
                title="PCA Score Map", xaxis_title="PC1 Score", yaxis_title="PC2 Score", height=450
            )
            show_fig(fig, "score_map")

        st.markdown("#### Step 4. Eigenshoes")
        st.write(
            "The first four principal components shown as 64 × 64 loading images, "
            "with the variance each explains."
        )
        n_show = min(4, max_pc)
        eig_items = [
            (model["V"][:, i], f"PC{i + 1} ({round(model['var_explained'][i] * 100, 1)}% variance)", "diff")
            for i in range(n_show)
        ]
        show_fig(shoe_fig(eig_items, rows=2, cols=2, height=500), "eigenshoes")

        st.markdown("#### Step 5. Scores")
        st.write("The selected photo's first K PC scores.")
        scores = project(x_sel, model, K)
        st.dataframe(
            pd.DataFrame({"PC": [f"PC{i + 1}" for i in range(len(scores))], "Score": np.round(scores, 2)}),
            hide_index=True,
            height=300,
        )

        st.markdown("#### Step 6. Rebuild")
        st.write("The photo rebuilt from the average shoe and the first K eigenshoes, for several K values.")
        K_values = list(dict.fromkeys(min(k, max_pc) for k in (1, 5, 20, K)))
        rebuild_items = [
            (rebuild(project(x_sel, model, k), model), f"K = {k}", "photo") for k in K_values
        ]
        show_fig(shoe_fig(rebuild_items, height=300), "rebuild_plot")

        st.markdown("#### More: Variance explained")
        K_var = min(K, len(model["var_explained"]))
        cum_pct = np.cumsum(model["var_explained"]) * 100
        st.write(f"The first {K_var} PCs explain {round(float(cum_pct[K_var - 1]), 1)}% of the total variance.")
        n_pc = min(100, len(cum_pct))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=np.arange(1, n_pc + 1), y=cum_pct[:n_pc], mode="lines", name="Cumulative"))
        sel_k = min(K, n_pc)
        fig.add_trace(
            go.Scatter(x=[sel_k], y=[cum_pct[sel_k - 1]], mode="markers", name="Selected K",
                       marker=dict(size=12, color="black"))
        )
        fig.update_layout(
            title="Variance Explained by PCA", xaxis_title="Number of PCs (K)",
            yaxis_title="Cumulative variance explained (%)", height=300, showlegend=False,
        )
        show_fig(fig, "variance_plot")

# ======================= Our Shoes ===================================
with tab_ours:
    st.subheader("Our Team's Shoes")
    st.write("Choose one of our team's real shoes and see how well PCA finds similar catalogue shoes.")

    ours = load_our_shoes()
    valid = ours[ours["exists"]].reset_index(drop=True)
    missing = ours[~ours["exists"]]

    if len(ours) == 0:
        st.info("No team shoe photos configured yet. Add www/our_shoes/ and our_shoes.csv.")
    else:
        if len(missing) > 0:
            st.warning("Missing image files: " + ", ".join(missing["filename"]))
        st.markdown(f"#### Team collection: {len(valid)} available photos")
        for start in range(0, len(valid), 3):
            cols = st.columns(3)
            for col, (_, row) in zip(cols, valid.iloc[start:start + 3].iterrows()):
                with col, st.container(border=True):
                    st.image(os.path.join(OUR_SHOES_DIR, row["filename"]), width=180)
                    st.markdown(f"**{row['member']}**")
                    st.write(f"Category: {row['category']}")

    st.divider()
    st.markdown("#### Choose a shoe")
    if len(valid) == 0:
        st.caption("Add valid team shoe photos to enable selection.")
    else:
        labels_map = {
            row["filename"]: f"{row['member']} — {row['category']} — {row['filename']}"
            for _, row in valid.iterrows()
        }
        chosen = st.selectbox("Select a team shoe", list(labels_map), format_func=labels_map.get)
        row = valid[valid["filename"] == chosen].iloc[0]
        try:
            x_our = prep_photo(os.path.join(OUR_SHOES_DIR, row["filename"]))
        except Exception:
            x_our = None
            st.error("Could not process this team photo. Use a JPG or PNG image.")

        if x_our is not None:
            r_our = search_shoe(x_our, model, K, exclude_id=None, n_top=5)
            st.divider()
            st.subheader("Best matched")
            best_x = read_shoe(os.path.join(SHOE_DIR, f"{r_our['best_id']:04d}.png"))
            fig = shoe_fig(
                [
                    (x_our, f"Our shoe: {row['member']}", "photo"),
                    (best_x, f"Best match: id {r_our['best_id']}<br>({r_our['top5']['category'].iloc[0]})", "photo"),
                ],
                height=300,
            )
            show_fig(fig, "our_best_plot")
            c1, c2 = st.columns([7, 5])
            with c1:
                st.markdown("#### Top 5 Matches")
                st.dataframe(r_our["top5"], hide_index=True)
            with c2:
                st.markdown("#### Prediction")
                show_prediction(r_our, row["category"])

# ======================= Data 1 ======================================
with tab_data1:
    try:
        import data1  # port of data1_module.R: define render() in data1.py

        data1.render()
    except ModuleNotFoundError as e:
        if e.name != "data1":
            raise
        st.info("Data 1 tab is not ported yet. Add data1.py (with a render() function) next to app.py.")

# ======================= AI ==========================================
with tab_ai:
    st.markdown("#### Ethics statement")
    st.write(
        "We understand the rules on data and AI use for this project, including following the license "
        "and privacy rules of every dataset we used, understanding all of our code, and knowing that "
        "presenting AI output as our own work may be academic misconduct. We certify that we have "
        "followed all of them. Any violation is our responsibility, and we agree to receive an F in "
        "this course if we have not."
    )
    st.write("Signed: KiM Seoyun, Kim Taeeun, Lee Eunseo, Yang Yoonyeong, Keng Kit Wayne Wee")

    st.markdown("#### What AI did and what we did")
    ai_table = pd.DataFrame(
        {
            "Tab": ["Shoe Search", "Explain PCA", "Our Shoes", "Data 1"],
            "What AI did": [
                "Eunseo: AI explained the UI/server structure and wrote the server code for Shoe Search "
                "and the code to change the tab panel layout by answering questions. Ai also explained the "
                "cause of the errors that occurred and described the function of each code.",
                "Wayne: I used AI to enhance and debug the implementation of different stages of PCA in the "
                "Shiny app. / Yoonyeong: PCA Model- AI helped drafting R functions for building the PCA "
                "model, projecting a new photo, and checking which K works best.",
                "Seoyun: AI helped me write code and organize the Our Shoes tab.",
                "Taeeun: AI helped with statistical analysis and validation of the dataset, explained the "
                "results, and generated R Shiny code for the Data 1 tab. AI also suggested visualization "
                "methods based on the analysis results.",
            ],
            "What we did": [
                "Organized the input and output of Shoe Search and requested code from the AI. I asked about "
                "the parameters and functions for each code and summarized the responses. I identified and "
                "fixed errors.",
                "I reviewed and adapted the implementation to fit our developed PCA model and existing app "
                "structure, testing each component using different shoe inputs, K values, etc. to check the "
                "resulting visualisations and PC scores behaved as intended / PCA Model : I built the model "
                "from the 2,000 catalogue photos only, studied functions until I could explain it, chose the "
                "default K from the leave on out results, merged the code into the team app and checked it on "
                "the self-check photos.",
                "I collected the shoe photos, fixed errors, and added the team logo to the navigation panel.",
                "I reviewed and interpreted the statistical results provided by AI and suggested visualization "
                "directions based on my understanding. I selected appropriate visualizations considering the "
                "project's objectives and practical feasibility.",
            ],
        }
    ).set_index("Tab")
    st.table(ai_table)

    st.markdown("#### Reflection")
    reflection = pd.DataFrame(
        {
            "Member": ["Taeeun", "Wayne", "Yoonyeong", "Eunseo", "Seoyun"],
            "Reflection": [
                "I realized that it is important not to blindly accept AI-generated results, but to "
                "understand each stage of the project and carefully select appropriate outputs. I also "
                "learned the importance of balancing my intended visualizations with what is technically "
                "feasible. This experience taught me that AI is a useful tool, but making informed decisions "
                "throughout the project is my responsibility.",
                "AI was helpful overall in helping me translate the PCA concepts into suitable R code and "
                "implement the visualisations we wanted. It definitely was the best in identifying faulty "
                "parts of the code when it did not run as expected, especially when it came to the differing "
                "results based on the K values. Ultimately, rigorous testing was essential to ensure the "
                "output and interface behaved as intended.\n\nI also got a better conceptual understanding of "
                "PCA through the first-hand implementation. Running through the entire process from "
                "representing the shoe images by their PC scores, then seeing how the principal components "
                "capture different patterns and finally seeing the effect of K on the reconstruction. "
                "Ultimately, this experience also reassured the idea of how working alongside AI will be the "
                "future and how vital it is to interpret AI output and suggestions and test them.",
                "AI helped me understand PCA as a search tool such as why a new photo must be projected with "
                "the catalogue's own average and components. But AI also made mistakes. It first told us "
                "misread timing results, saying our PCA took seconds when it actually took about a minute. It "
                "even automatically modified our code because it seems not efficient but nothing clearly "
                "affected our results(non-efficient). Also one seI f-check shoe data didn’t categorized well, "
                "but when i asked if our code works on test data(self-check), it said nothing is wrong. It "
                "changes original data to fit in model we built. So I learned that AI output must be checked "
                "against the original sources and real results.",
                "Through Q&A with AI, I understood the concepts of PCA, the structure of shiny apps, and file "
                "paths. I was able to better understand the app building process by going through the process "
                "of requesting code-specific parameters and other code performing similar roles, and asking "
                "questions about them",
                "AI helped me solve coding problems, but some suggestions needed corrections. I learned how to "
                "fix errors and check AI-generated code. AI was like a lighthouse, guiding me while I made the "
                "final decisions.",
            ],
        }
    ).set_index("Member")
    st.table(reflection)
