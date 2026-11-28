# Lab 02: LLMs in Everyday Life – The Distracted Student

**Module:** PUSL 3205 – Large Language Models and Generative AI  
**Laboratory Session:** Lab 02 – AI in Everyday Challenges  
**Assigned Track:** Group 2 – The Distracted Student  
**Product Name:** FocusFlow (Co-Pilot: Chuti)  
**Documentation:** [`group-activity/`](group-activity/)

---

## Laboratory Session
Lab 02 – AI in Everyday Challenges (Collaborative Product Development)

---

## Objective
Apply a Large Language Model (LLM) as an active product-development partner to systematically analyze, scope, architect, and evaluate an intelligent solution for an everyday student challenge, exercising critical evaluation, problem scoping, and ethical considerations.

---

## Tasks and Implementation

1. **Reviewed the Challenge Brief:** Analyzed Group 2 (*The Distracted Student*), focusing on avoidance, cognitive fatigue, environmental interruptions, and comprehension friction among university students ([`group-members.md`](group-activity/group-members.md)).
2. **LLM Collaborative Ideation:** Leveraged an LLM partner to explore divergent approaches to focus retention and task structuring, critically filtering invasive surveillance proposals ([`discussion-summary.md`](group-activity/discussion-summary.md)).
3. **Product Definition & Architectural Specification:** Formulated the **FocusFlow** concept featuring **Chuti** as the intelligent study co-pilot, combining adaptive cognitive-load sprint intervals with local semantic notification triage ([`activity-outcomes.md`](group-activity/activity-outcomes.md)).
4. **Visual Prototype & Interface Flow:** Designed a 3-screen mobile UI prototype (*Ask Chuti*, *Notification Triage*, and *Focus Sprint*).

---

## Product Summary: FocusFlow
FocusFlow is a zero-distraction intelligent study co-pilot designed to diagnose *why* a student loses focus—rather than relying solely on rigid timers or punitive blockers. Powered by an on-device small language model (SLM) and guided by **Chuti**, it breaks overwhelming study tasks into manageable steps, separates urgent academic *Signal* from distracting *Noise*, and offers quick conceptual explanations without pulling students into social feeds.

| Component | Specification |
|---|---|
| **Product Name** | FocusFlow (Co-Pilot: Chuti) |
| **Assigned Challenge** | Group 2 – The Distracted Student |
| **Target User** | University undergraduates balancing coursework, labs, and deadlines |
| **Core Features** | Focus Sprint task breakdown, Signal vs. Noise notification triage, Ask Chuti study helper |
| **Privacy Approach** | Local on-device SLM triage; avoids intrusive webcam tracking and cloud chat logging |

---

## Results and Evidence

### 1. LLM Interaction & Prompt Engineering Evidence
Evidence of iterative prompting with the LLM partner for initial problem framing, concept generation, technical critique, and local SLM architecture:

*Initial Prompting (Challenge Brief):*  
![Prompting Evidence 1](screenshots/01-prompt-focusflow-brief.png)

*LLM Generated Product Concept & Target User:*  
![Prompting Evidence 2](screenshots/02-llm-focusflow-concept.png)

*Iterative Critique & Local SLM Prompt:*  
![Prompting Evidence 3](screenshots/03-prompt-focusflow-critique.png)

*LLM Critique & On-Device SLM Architecture:*  
![LLM Critique Evidence](screenshots/04-llm-focusflow-critique.png)

---

### 2. Visual Prototype / Interface Mock-up
The 3-screen prototype illustrates the core student workflow:
* **Ask Chuti:** Quick, bite-sized conceptual explanations (such as backpropagation intuition) with one-tap follow-ups and note saving.
* **Notification Triage:** Separates urgent *Signal* alerts from *Noise* held until a break while keeping `Shield: ON` locally.
* **Focus Sprint:** Tracks active study sessions, cognitive sprint pacing, and mini-steps with Chuti's support.

![FocusFlow Visual Prototype](screenshots/focusflow-mockup.png)

---

## Observations
* **Diagnosing Root Causes vs. Treating Symptoms:** Standard focus timers and blockers only address surface interruptions, whereas LLMs help structure vague tasks and explain difficult concepts before distractions take over.
* **Privacy & Practical Feasibility:** Webcam eye-tracking creates severe privacy, battery, and shared-space issues, making privacy-respecting local SLM triage a much stronger fit for students.

---

## Learning Outcomes
* Gained practical experience using an LLM as a collaborative product-development and critique partner.
* Learned to evaluate AI suggestions critically for privacy, feasibility, and student usability.
* Developed clear product documentation linking problem framing, architecture, prompt evidence, and UI prototyping.
