# Activity Outcomes – FocusFlow Product Specification

**Laboratory Session:** Lab 02 – AI in Everyday Challenges  
**Assigned Challenge:** Group 2 – The Distracted Student  
**Product Name:** FocusFlow (Study Co-Pilot: **Chuti**)  

---

## 1. Problem & Challenge Context
University students lose concentration due to avoidance when facing large tasks, cognitive fatigue during long study blocks, environmental notifications, and comprehension friction when hitting difficult topics. Basic timers and app blockers fail to address why students get distracted.

## 2. Target User
University undergraduates (and students handling heavy coursework, labs, and deadlines) who study across laptops and phones and want helpful focus support without feeling surveilled or punished.

## 3. Core Features
1. **Focus Sprint & Mini-Steps:** Breaks study goals into manageable mini-steps with an active focus timer and co-pilot pacing support.
2. **Signal vs. Noise Notification Triage:** Filters incoming alerts locally (`Shield: ON`) so urgent academic/family *Signal* items come through while *Noise* (social chats, promos, game alerts) is held until a break.
3. **Ask Chuti Companion:** Lets students ask quick questions during study/breaks (e.g., intuition behind backpropagation), request quick analogies, and save revision notes without wandering into distracting feeds.

## 4. Initial Technical & Privacy Architecture
* **Input & Context Layer:** Study task/mini-steps, active sprint state, and incoming notifications.
* **On-Device SLM & Reasoning Layer:** Local small language model (SLM) / LLM workflows for task breakdown, notification triage, and concise study explanations.
* **Privacy Safeguard:** Prioritizes local processing over invasive webcam monitoring or cloud logging of personal messages.
