---
title: "Authoring a socio-technical essay with a multi-agent system"
subtitle: "Post-lab 03 synthesis assignment · TPM034A — Machine learning for socio-technical systems"
author: "Faculty of Technology, Policy and Management · Delft University of Technology"
date: "Academic Year 2026–2027"
geometry: "top=2.0cm, bottom=2.0cm, left=2.2cm, right=2.2cm"
fontsize: 11pt
documentclass: article
colorlinks: true
linkcolor: blue!70!black
urlcolor: blue!70!black
header-includes:
  - \usepackage{booktabs}
  - \usepackage{tabularx}
  - \usepackage{array}
  - \usepackage{enumitem}
  - \setlist{noitemsep, topsep=2pt, parsep=1.5pt}
  - \usepackage{fancyhdr}
  - \pagestyle{fancy}
  - \setlength{\headheight}{15pt}
  - \fancyhead[L]{\small\color{gray}TPM034A · Post-lab 03 agentic essay guide}
  - \fancyhead[R]{\small\color{gray}TU Delft}
  - \fancyfoot[C]{\small\thepage}
  - \usepackage{tcolorbox}
  - \tcbuselibrary{skins,breakable}
  - \usepackage{tikz}
  - \usetikzlibrary{shapes.geometric, arrows.meta, positioning, calc}
  - \usepackage{microtype}
  - \usepackage{needspace}
---

\begin{tcolorbox}[colback=blue!5!white, colframe=blue!60!black, title=\textbf{Prerequisite: Complete Lab Session 03 first}, arc=3pt]
This activity takes place \textbf{after you have completed the computational workbook} (\texttt{lab\_session\_03.ipynb}). Being familiar with the Rotterdam street-level dataset, ADE20K semantic classes, and regression models will help you direct your agent team.
\end{tcolorbox}

# 1. Introduction and objectives

In **Lab Session 03**, you explored how computer vision and machine learning can model perceived urban attractiveness in Rotterdam using street-level imagery. You worked with 150 semantic categories from Mask2Former, performed feature selection, and evaluated Multiple Linear Regression, Random Forest, and MLP models.

After finishing the lab, your task is to write a **2- to 3-page scientific essay** examining a socio-technical topic or question drawn from the lab's methods or findings. Your essay must include **at least one empirical figure or map** generated directly from the lab's data or code.

To do this, you will **set up and direct a multi-agent workflow**. Rather than accepting AI-generated text passively, you will coordinate specialized AI agents while keeping full ownership of your ideas, code, and final writing.

---

# 2. Human-in-the-loop authorship and configuring your agentic system

### The human-in-the-loop philosophy
The main idea behind this assignment is **human-in-the-loop collaboration**:

* **You are the author:** You choose the research question, plan your argument structure, inspect and run the visualization code, and edit every paragraph.
* **Agents act as assistants:** Agents help you look up academic concepts, write or debug Python plotting scripts, refine wording, and check your reasoning for gaps.
* **No one-shot generation:** Asking an AI to write the whole essay in one prompt skips the learning process. Your agents are instructed to work step by step, section by section, under your supervision.

```{=latex}
\begin{center}
\resizebox{0.94\linewidth}{!}{%
\begin{tikzpicture}[
  font=\small,
  studentbox/.style={draw=blue!75!black, fill=blue!6, rounded corners=4pt, thick, align=center, inner xsep=8pt, inner ysep=6pt, minimum height=1.4cm},
  govbox/.style={draw=teal!75!black, fill=teal!6, rounded corners=4pt, thick, align=center, inner xsep=6pt, inner ysep=6pt, minimum height=1.65cm},
  inputbox/.style={draw=purple!75!black, fill=purple!6, rounded corners=4pt, thick, align=center, inner xsep=6pt, inner ysep=6pt, minimum height=1.65cm},
  agentbox/.style={draw=orange!80!black, fill=orange!7, rounded corners=4pt, thick, align=center, inner xsep=5pt, inner ysep=6pt, minimum height=2.0cm},
  writerbox/.style={draw=red!70!black, fill=red!6, rounded corners=4pt, thick, align=center, inner xsep=6pt, inner ysep=6pt, minimum height=1.95cm},
  arr/.style={-{Stealth[scale=0.9]}, semithick, draw=gray!65!black}
]

%% ========================================================
%% ROW 1: Student (Lead Author)
%% ========================================================
\node[studentbox, text width=14.8cm, anchor=north] at (0, 0) (student) {
  \textbf{Student --- lead author and main investigator}\\[3pt]
  \footnotesize
  Directs inquiry \quad\textbullet\quad Defines topic \& structure \quad\textbullet\quad Validates empirical figure\\[2pt]
  Checks all citations \& claims \quad\textbullet\quad Holds final editorial sign-off
};

%% ========================================================
%% ROW 2: Workspace Setup (Governance & Blueprints)
%% ========================================================
\node[govbox, text width=7.0cm, anchor=north] at (-3.8, -2.1) (gov) {
  \textbf{Central governance} \enspace {\scriptsize\texttt{agents.md}}\\[3pt]
  \footnotesize
  Human-in-the-loop rules \textbullet\ Supervised drafting\\[2pt]
  Anti-hallucination protocol \textbullet\ APA style only
};

\node[inputbox, text width=7.0cm, anchor=north] at (3.8, -2.1) (blueprints) {
  \textbf{Role blueprint inputs} \enspace {\scriptsize\texttt{agent\_inputs/}}\\[3pt]
  \footnotesize
  5 specification files provided to your AI\\[2pt]
  to define and register each specialized skill
};

%% ========================================================
%% ROW 3: Research & Evidence Agents (All aligned at y = -4.55)
%% ========================================================
\node[agentbox, text width=4.6cm, anchor=north] at (-5.0, -4.55) (domain) {
  \textbf{1.\enspace Domain expert}\\[2pt]
  {\scriptsize\texttt{domain\_expert.md}}\\[3pt]
  \footnotesize Lab 03 data, 150 ADE20K\\classes \& model metrics
};

\node[agentbox, text width=4.6cm, anchor=north] at (0, -4.55) (lit) {
  \textbf{2.\enspace Literature advisor}\\[2pt]
  {\scriptsize\texttt{literature\_advisor.md}}\\[3pt]
  \footnotesize STS theories, urbanism,\\verified APA references
};

\node[agentbox, text width=4.6cm, anchor=north] at (5.0, -4.55) (figcoder) {
  \textbf{3.\enspace Figure coder}\\[2pt]
  {\scriptsize\texttt{figure\_coder.md}}\\[3pt]
  \footnotesize Python \& GeoPandas,\\300\,DPI publication plots
};

%% ========================================================
%% ROW 4: Synthesis & Quality Control Agents (Aligned at y = -7.35)
%% ========================================================
\node[writerbox, text width=7.0cm, anchor=north] at (-3.8, -7.35) (writer) {
  \textbf{4.\enspace Writing partner} \enspace {\scriptsize\texttt{writing\_partner.md}}\\[3pt]
  \footnotesize
  Academic drafting \textbullet\ Section-by-section co-authoring\\[2pt]
  Synthesis \& 2--3 page limit adherence
};

\node[writerbox, text width=7.0cm, anchor=north] at (3.8, -7.35) (reviewer) {
  \textbf{5.\enspace Peer reviewer} \enspace {\scriptsize\texttt{critical\_reviewer.md}}\\[3pt]
  \footnotesize
  Reviews arguments \textbullet\ Verification of claims\\[2pt]
  Checks figure--text alignment \textbullet\ Flags errors
};

%% ========================================================
%% ARROWS: Clean, logical, strictly between adjacent layers
%% ========================================================

% Layer 1 <--> Layer 2
\draw[arr, <->] (gov.north) -- (gov.north |- student.south);
\draw[arr, <->] (blueprints.north) -- (blueprints.north |- student.south);

% Layer 2 --> Layer 3 (Governance & Blueprints instantiate Research Agents)
\draw[arr] (gov.south -| domain.north) -- (domain.north);
\draw[arr] (blueprints.south -| figcoder.north) -- (figcoder.north);
\draw[arr] ($(gov.south)!0.7!(gov.south east)$) -- (lit.115);
\draw[arr] ($(blueprints.south)!0.7!(blueprints.south west)$) -- (lit.65);

% Layer 3 --> Layer 4 (Research flows into Synthesis & Review)
\draw[arr] (domain.south) -- (domain.south |- writer.north);
\draw[arr] (figcoder.south) -- (figcoder.south |- reviewer.north);
\draw[arr] ($(lit.south)!0.4!(lit.south west)$) -- ($(writer.north)!0.8!(writer.north east)$);
\draw[arr] ($(lit.south)!0.4!(lit.south east)$) -- ($(reviewer.north)!0.8!(reviewer.north west)$);

\end{tikzpicture}%
}
\end{center}
```

### How to configure your agentic system from scratch
Multi-agent workflows differ from standard chatbots because they rely on clear **workspace rules** and **specialized skills**.

Rather than giving you a pre-built black-box setup, we provide the **input specifications** in the `agent_inputs/` folder and the workspace rules in `agents.md`. Your completed Lab Session 03 itself (`../lab_session_03.ipynb` and the `../data/` folder) serves as the empirical resource for your agents. First, instruct your AI environment (such as Google Antigravity, Claude Code, Cursor, or ChatGPT) to read these files and create the five-agent team.

Paste the bootstrap prompt from `prompt_bootstrap.md` into your AI assistant:
\begin{tcolorbox}[colback=gray!6!white, colframe=gray!40!black, arc=2pt, left=8pt, right=8pt, top=4pt, bottom=4pt]
\footnotesize\ttfamily
"Create a multi-agent team in this workspace following the rules in \textbf{agents.md}. Use the five blueprint files in \textbf{agent\_inputs/} to create and save the five specialized skills inside a \textbf{skills/} folder within this project directory (not globally): (1) domain-expert, (2) literature-advisor, (3) figure-coder, (4) writing-partner, and (5) critical-reviewer. Ground all data discussions in my completed \textbf{../lab\_session\_03.ipynb} notebook and \textbf{../data/} folder, and enforce APA citation format. Confirm once all 5 skills are saved in \textbf{skills/}."
\end{tcolorbox}

Your AI tool will read the blueprint files, register each role, and apply the workspace rules. Once set up, you can ask your AI to switch roles as you work (for example: *"Now acting as the figure-coder, help me write a GeoPandas script to map prediction residuals across Rotterdam hexagons"*).

---

\needspace{8\baselineskip}
# 3. Broad thematic exploration areas

You are free to formulate your own research question and angle. To give you starting points without restricting your topic, consider these broad areas:

1. **Municipal governance and algorithmic resource allocation:**  
   *How should municipal planners use (or avoid using) automated visual scores to guide public investments, greening programs, or maintenance budgets? What are the risks of relying heavily on quantitative indicators in urban management?*
2. **Computer vision methodology and representation biases:**  
   *Whose definition of "attractiveness" is captured in the training labels? How do street-level image collection methods (camera angles, seasonal foliage, weather, occlusion by vehicles) bias perception models?*
3. **Socio-spatial equity and environmental justice:**  
   *Lab 03 shows that tree and vegetation coverage are the strongest positive predictors of perceived livability. Could a municipal policy aimed mainly at increasing visual greenery contribute to "green gentrification" and affect housing affordability?*
4. **Model interpretability versus predictive performance:**  
   *In public policy, is an interpretable Multiple Linear Regression model with transparent semantic coefficients preferable to a non-linear Random Forest or Multi-Layer Perceptron, even if the latter achieves higher predictive accuracy?*
5. **Open socio-technical inquiry:**  
   *Any other relevant question from your work in Lab 03 that connects machine learning methods with urban policy or social theory.*

---

# 4. Essay requirements and core structure

Your essay must be **2 to 3 pages long** (roughly 1,000 to 1,500 words, including figures, captions, and references). You are free to organize your own subheadings, provided your essay follows a clear academic flow:

### A. Title, author details, and abstract (~100 words)
A clear title and a short summary of your research question, empirical finding, and main takeaway.

### B. Introduction (~0.5 page)
- Introduces the socio-technical context in Rotterdam.
- States your central question or dilemma.
- Outlines your argument and the structure of the essay.

### C. Body: Empirical visual analysis and socio-technical discussion (~1.5–2.0 pages)
- **Empirical figure:** You must include at least one map or chart (e.g., GeoPandas spatial map, residual plot, feature importance comparison, or scatter plot) generated with Python code from the Lab 03 datasets.
- **Data interpretation:** Explain clearly what the figure shows and how it supports your argument.
- **Socio-technical discussion:** Connect your empirical findings with relevant literature (e.g., urban planning theory, algorithmic fairness, socio-technical systems). Discuss trade-offs, limitations, and who benefits or bears the costs.

### D. Conclusion and policy implications (~0.5 page)
- Summarize your main findings without repeating the introduction.
- Offer practical, balanced recommendations for urban planners in Rotterdam.
- Note study limitations and open questions.

### E. References
All in-text citations and the reference list must follow **APA format (7th edition)**. Every cited reference must be a real, verifiable publication.

---

# 5. The five proposed agent roles and blueprints

To build your multi-agent team, we provide five role blueprint files in the `agent_inputs/` folder:

\begin{table}[h!]
\centering
\small
\begin{tabularx}{\textwidth}{l l >{\raggedright\arraybackslash}X}
\toprule
\textbf{Agent role} & \textbf{Blueprint input file} & \textbf{Primary assistance capability} \\
\midrule
\textbf{Domain expert} & \texttt{agent\_inputs/domain\_expert.md} & Provides factual details on Lab 03 data, 150 ADE20K classes, Rotterdam hexagons, and model outputs. \\
\addlinespace
\textbf{Literature advisor} & \texttt{agent\_inputs/literature\_advisor.md} & Suggests relevant theoretical concepts (STS, Jane Jacobs, green gentrification, algorithmic accountability) and APA search keywords. \\
\addlinespace
\textbf{Figure coder} & \texttt{agent\_inputs/figure\_coder.md} & Writes clean Python, GeoPandas, and Matplotlib code to generate clear figures (300 DPI, colorblind-safe) from lab data. \\
\addlinespace
\textbf{Writing partner} & \texttt{agent\_inputs/writing\_partner.md} & Helps organize paragraphs, maintain an academic tone, stay concise, and keep your own voice. \\
\addlinespace
\textbf{Peer reviewer} & \texttt{agent\_inputs/critical\_reviewer.md} & Acts as a peer reviewer; checks whether claims match the empirical figure, spots logical gaps, and flags potential hallucinations. \\
\bottomrule
\end{tabularx}
\end{table}

> **Extensibility:** You can adapt these roles or add custom agents (e.g., an *Urban Planner Persona* or *Ethics Auditor*) by adding new Markdown files in `agent_inputs/`.

---

# 6. Step-by-step: How to build and run your agents

You can run this workflow in any agent-enabled tool (such as **Google Antigravity**, **Claude Code**, **Cursor**, or interactive LLM workspaces).

### Step 1: Inspect central governance (`agents.md`)
Read `agents.md` in this folder. It sets the workspace rules: **you are the lead author**, agents must not write the essay in a single shot, and fabricated references are prohibited.

### Step 2: Initialize your multi-agent team (`prompt_bootstrap.md`)
Paste the text from **`prompt_bootstrap.md`** into your AI assistant. This prompt tells the AI to read `agents.md`, load the five blueprints in `agent_inputs/`, use your completed `lab_session_03.ipynb` notebook and `data/` folder as the empirical resource, and wait for your instructions.

### Step 3: Define topic and outline (student + literature advisor)
Work with your **Literature Advisor** and **Domain Expert** to narrow down your question and draft a bulleted outline for the Introduction, Body, and Conclusion.

### Step 4: Generate your empirical figure (student + figure coder)
Ask your **Figure Coder** to help write a Python script (or notebook cell) that loads data from `lab_session_03/data/` and creates your chosen visualization. Run the script, inspect the output, and save the image as `figure_empirical.png`.

### Step 5: Draft and synthesize (student + writing partner)
Draft section by section with your **Writing Partner**. Supply your own bullet points, refer directly to Figure 1 in your text, and keep the total length within 2 to 3 pages.

### Step 6: Peer review and audit (student + peer reviewer)
Send your draft to the **Peer Reviewer** (`critical_reviewer.md`) to check whether your claims match the empirical figure and verify that all APA citations are real and accurate.

---

# 7. Submission deliverables and evaluation criteria

\begin{tcolorbox}[colback=blue!5!white, colframe=blue!60!black, title=\textbf{Submission instructions (Brightspace dropbox)}, arc=3pt]
\raggedright
\textbf{Note on grading:} This activity is \textbf{not graded}, as it is intended as a practical exercise to reflect on Lab 03 and practice working with multi-agent systems. However, \textbf{all students are required to submit their work to the Brightspace assignment dropbox}.

\vspace{4pt}
Please submit a single \texttt{.zip} archive (e.g., \texttt{Lab03\_Essay\_[StudentID].zip}) containing \textbf{only} the following two items:
\begin{enumerate}[leftmargin=16pt, noitemsep, topsep=2pt]
  \item \textbf{Your scientific essay (PDF):} 2 to 3 pages (including title, abstract, empirical figure, and references in APA format).
  \item \textbf{Your \texttt{skills/} folder:} All agent skill files generated in your workspace (including any customized or additional skills you created).
\end{enumerate}
\vspace{2pt}
Do not include datasets, scripts, or extra files—only the essay and your \texttt{skills/} folder compressed into one \texttt{.zip} file. Upload it to the designated \textbf{Lab Session 03 Essay} dropbox on Brightspace by the announced deadline.
\end{tcolorbox}

\vspace{0.2cm}

\needspace{12\baselineskip}
Although this activity is not graded with a numerical mark, the table below summarizes the criteria used to review your work and provide feedback:

\begin{table}[h!]
\centering
\small
\begin{tabularx}{\textwidth}{l p{2.0cm} >{\raggedright\arraybackslash}X}
\toprule
\textbf{Criterion} & \textbf{Focus} & \textbf{Expectation} \\
\midrule
\textbf{Socio-technical depth} & 30\% & Clear analysis connecting computational methods (segmentation and regression) with real-world urban and social implications. \\
\addlinespace
\textbf{Empirical evidence and figure} & 25\% & Clear visual figure generated from Lab 03 data, with an accurate interpretation supporting the essay's main point. \\
\addlinespace
\textbf{Argumentative structure} & 25\% & Logical flow (Introduction, Body, Conclusion) and concise writing within the 2–3 page limit. \\
\addlinespace
\textbf{Human supervision and agent setup} & 20\% & Clear authorship, accurate fact-checking, and well-structured agent definitions in your submitted \texttt{skills/} folder. \\
\bottomrule
\end{tabularx}
\end{table}

\begin{tcolorbox}[colback=gray!6!white, colframe=gray!40!black, arc=2pt, title=\textbf{Summary of key files in this folder}]
\footnotesize
\begin{itemize}[leftmargin=12pt]
  \item \texttt{instructions.pdf}: This guide.
  \item \texttt{agents.md}: Core rules and governance for your multi-agent workspace.
  \item \texttt{prompt\_bootstrap.md}: Master prompt to paste into your AI assistant to instantiate the skills and launch the team.
  \item \texttt{agent\_inputs/}: Modular blueprint files for the 5 specialized agent roles.
  \item \texttt{../lab\_session\_03.ipynb} \& \texttt{../data/}: Your completed Lab 03 notebook and datasets (the empirical resource for your agents).
\end{itemize}
\end{tcolorbox}
