"""
STEP 1 — Generate Massive Student Dataset (1,00,000 samples)
Rich, varied insight text so LLM learns real language patterns.
Run: python step1_generate_dataset.py
"""

import pandas as pd
import numpy as np
import random
import os

random.seed(42)
np.random.seed(42)

# ═══════════════════════════════════════════════════════════
# 200+ INSIGHT TEMPLATES — varied language so model learns
# real sentence patterns, not just memorized phrases
# ═══════════════════════════════════════════════════════════

INSIGHTS = {

# ──────────────────────────────────────────
# HIGH RISK (low study, high distraction)
# ──────────────────────────────────────────
"high_risk_negative": [
    "This student is in a critical academic danger zone. Social media consumption has completely overtaken study time, and the downward trend shows no sign of reversing without immediate intervention.",
    "Urgent action is required. The student spends the majority of available hours on entertainment platforms while academic engagement has fallen to dangerously low levels.",
    "The behavioral data reveals a severe imbalance. Entertainment and social media dominate this student's screen time while productive study sessions have nearly disappeared entirely.",
    "This pattern is a red flag. The student's distraction ratio has crossed critical thresholds and the declining weekly trend indicates the situation is getting worse, not better.",
    "A serious academic crisis is unfolding. The data shows consistent neglect of study activities combined with excessive social media usage that is eroding academic potential day by day.",
    "The numbers tell a concerning story. With study time accounting for less than a quarter of total screen activity, this student risks falling behind irreparably without structured support.",
    "Immediate counselor involvement is recommended. The student's behavioral pattern reflects deep disengagement from academic responsibilities coupled with compulsive entertainment consumption.",
    "This student's digital habits have become a barrier to learning. Social platforms are consuming time that should be dedicated to study, and the trend is accelerating in the wrong direction.",
    "The data paints a stark picture of academic neglect. Entertainment usage has tripled effective study time, and the negative trend slope confirms this is not a temporary fluctuation.",
    "Critical intervention needed. The student is spending more than two-thirds of screen time on distraction-heavy platforms while barely engaging with any form of academic content.",
    "This student is on a path toward academic failure if current habits persist. The ratio of entertainment to study is alarmingly high and has been worsening over the observed period.",
    "The behavioral profile matches that of a severely disengaged learner. Without a structured digital wellness intervention, academic performance will continue to deteriorate significantly.",
    "Red alert status detected. Study engagement is at its lowest recorded level while social media usage continues to climb. This student needs a comprehensive behavior change plan immediately.",
    "The student's time allocation reveals a fundamental misalignment with academic goals. Nearly all productive hours are being absorbed by passive entertainment consumption.",
    "Academic burnout or severe disengagement is indicated by this pattern. The student has effectively stopped studying while social and entertainment platforms fill every available hour.",
],

"high_risk_stable": [
    "The student remains stuck in a high-risk behavioral pattern. Although things have not worsened recently, the persistently low study engagement paired with high distraction is a chronic problem requiring attention.",
    "A plateau in the wrong place. The student's distraction remains consistently high and study engagement consistently low, suggesting entrenched habits that will not change without external support.",
    "Stability here is not reassuring. The student has stabilized at a level of academic disengagement that will produce poor results unless deliberate intervention breaks this cycle.",
    "The pattern is worryingly consistent. Week after week, social media usage dominates while academic activities remain minimal. This is no longer a temporary phase but an established habit.",
    "Persistent low study with high distraction is the defining pattern here. The student has not deteriorated further, but without change, long-term academic outcomes will be severely compromised.",
    "The lack of negative trend is cold comfort. The student is locked into a behavioral routine that heavily favors entertainment over academics, and routine itself is now the obstacle to change.",
    "This student has settled into a comfortable but academically destructive pattern. Consistent high distraction and low study represent a stable but unsustainable academic trajectory.",
    "The stable trend masks a serious underlying problem. Day after day the student chooses entertainment over study, and this consistency signals deep-rooted disengagement that needs professional support.",
],

# ──────────────────────────────────────────
# MODERATE RISK (mixed signals)
# ──────────────────────────────────────────
"moderate_risk_stable": [
    "The student shows average academic engagement with room for meaningful improvement. Time is being divided somewhat equally between study and entertainment, suggesting a lack of clear academic prioritization.",
    "A balanced but underperforming pattern is visible here. The student allocates similar time to study and distraction, which is unlikely to produce strong academic results without greater focus.",
    "Moderate engagement detected. The student is neither excelling nor in crisis, but the current balance of study versus entertainment leaves significant potential untapped.",
    "This student is coasting in the middle ground. Study sessions happen but are frequently offset by equal or greater entertainment consumption, limiting the depth of learning achieved.",
    "The data suggests a student who studies when necessary but does not push beyond the minimum required effort. This approach may sustain average grades but will not unlock the student's full capability.",
    "Performance is acceptable but not aspirational. The student engages with academic content regularly but allows substantial distraction to dilute the quality and quantity of effective study time.",
    "A steady but unremarkable pattern. Study happens alongside significant entertainment usage, creating a learning environment that is fragmented and less effective than focused study sessions would allow.",
    "The student is doing just enough. Study time is present but not prioritized over entertainment, and without a deliberate push toward better habits, academic outcomes will remain mediocre.",
    "Mixed signals from this student's behavioral data. There is genuine academic engagement, but it competes directly with substantial entertainment usage in a way that limits overall effectiveness.",
    "The current pattern is sustainable but not growth-oriented. To move from average to excellent, this student needs to consciously shift the balance toward deeper and more consistent study habits.",
],

"moderate_risk_positive": [
    "Encouraging signs of improvement. The student is gradually shifting time toward academic activities, and if this positive trend continues, a significant upgrade in performance is within reach.",
    "The data shows a student who is beginning to take academics more seriously. Study time is growing and distraction is shrinking slightly, pointing toward a healthier and more productive routine.",
    "A positive trajectory is emerging from what was previously an average pattern. The student deserves recognition for this upward shift and should be encouraged to maintain momentum.",
    "Things are moving in the right direction. The student's study engagement is climbing while entertainment time is being better managed, suggesting growing self-awareness and academic motivation.",
    "This student is figuring it out. The gradual improvement in study ratio combined with reduced distraction points to a learner who is developing better academic habits through experience.",
    "A promising development is visible in the trend data. The student's commitment to studying appears to be growing, and with continued encouragement this moderate performer could become a strong one.",
    "The upward trend is the most important feature of this data. A student moving from moderate to strong engagement is demonstrating the kind of self-regulation that leads to real academic success.",
],

"moderate_risk_negative": [
    "A worrying decline is beginning to appear in what was previously a moderate pattern. Study time is shrinking and distraction is growing, and this trajectory needs to be addressed before it worsens.",
    "The student is sliding from average toward risk territory. The negative trend in study engagement combined with increasing entertainment time is an early warning sign that deserves prompt attention.",
    "What was once a manageable balance is deteriorating. The student's academic engagement is declining gradually while social media and entertainment usage are filling the gap.",
    "A downward drift is evident in the data. The student who was previously maintaining adequate study habits is now showing signs of disengagement that could lead to a more serious problem.",
    "The negative trend is concerning for a student who was previously holding steady. Something has changed in this student's motivation or circumstances that is pulling them away from academic focus.",
],

# ──────────────────────────────────────────
# LOW RISK / HIGH ACHIEVER
# ──────────────────────────────────────────
"low_risk_positive": [
    "Outstanding academic behavior. This student has achieved an excellent balance of focused study and minimal distraction, and the positive trend confirms this is not a lucky streak but a genuine habit.",
    "This student exemplifies academic self-discipline. High study engagement, low distraction, and a rising trend create a profile that is associated with strong academic outcomes and long-term success.",
    "Exceptional performance profile detected. The student consistently dedicates the majority of screen time to productive academic activity while keeping entertainment consumption impressively low.",
    "The data describes a highly motivated and focused learner. This student has developed the kind of disciplined digital habits that distinguish high academic achievers from their peers.",
    "Everything is trending in the right direction for this student. Study engagement is strong and growing, distraction is minimal and shrinking, and the overall picture is one of serious academic commitment.",
    "A model behavioral pattern. This student has demonstrated that it is possible to use technology productively, channeling screen time predominantly into learning rather than passive entertainment.",
    "Top-tier academic engagement confirmed. The student's study-to-distraction ratio is among the healthiest in the dataset, and the positive trend suggests this excellence is being sustained consciously.",
    "This student is doing everything right. Regular, extended study sessions dominate the schedule while social media usage is kept to a sensible minimum, creating conditions for genuine mastery.",
    "The behavioral profile here is inspiring. A learner who consistently chooses study over entertainment and shows improvement over time is building habits that will serve them throughout their academic career.",
    "Superb academic discipline on display. This student has internalized the value of focused learning time and consistently acts on that understanding, producing a behavioral pattern worth celebrating.",
    "The numbers confirm what great academic habits look like in practice. High study time, low distraction, rising trend, and a clear alignment between behavior and academic goals.",
    "This student has cracked the code of productive screen time. By keeping social media to a minimum and using YouTube primarily for educational content, they have created a sustainable learning routine.",
    "Excellent trajectory continues. The student's commitment to academic work is deepening over time while entertainment remains a well-managed part of their routine rather than a dominant force.",
    "A genuinely impressive academic profile. The student combines consistent high study engagement with a sensible approach to entertainment, achieving the kind of balance that maximizes learning output.",
    "This learner represents the highest tier of academic self-regulation. The data shows not just strong current habits but a positive direction of change that speaks to growing maturity and focus.",
],

"low_risk_stable": [
    "Strong and consistent academic habits are the defining feature of this student's data. High study engagement is maintained reliably over time, creating a stable foundation for academic success.",
    "This student has established a healthy and effective study routine. While there is no dramatic upward trend, the consistency of strong academic engagement is itself a valuable and admirable quality.",
    "Reliable excellence. The student does not fluctuate wildly but maintains a steady high level of academic engagement, which is often more valuable than short bursts of intense studying.",
    "A steady high performer. This student has found a sustainable academic rhythm that keeps study engagement high and distraction low without burning out or needing external motivation.",
    "Consistent and commendable behavior. The student's stable high study ratio reflects well-established habits and a clear understanding of personal academic priorities.",
    "The student demonstrates admirable consistency. Strong study engagement is maintained day after day with minimal distraction, reflecting a disciplined approach to managing both learning and leisure.",
    "This student has settled into a productive and sustainable academic lifestyle. The data shows no concerning fluctuations, just steady, reliable commitment to learning.",
],

# ──────────────────────────────────────────
# RECOVERING / IMPROVING from risk
# ──────────────────────────────────────────
"recovering": [
    "A recovery is clearly underway for this student. After a period of low engagement, study time is increasing and the positive trend reflects growing motivation that deserves active encouragement.",
    "The student is working their way back. Previous periods of high distraction and low study are giving way to more productive habits, and this upward movement should be recognized and reinforced.",
    "Real progress is being made here. A student who was struggling with academic engagement is demonstrating genuine improvement, and the trend data confirms this is not a one-time occurrence.",
    "This is a turnaround story in the making. Study time is climbing, distraction is being reduced, and the student appears to be finding a new academic rhythm after a difficult period.",
    "The comeback is real. The student has made a meaningful shift in habits, increasing productive study time while pulling back from excessive entertainment usage. This effort deserves acknowledgment.",
    "Positive change is taking hold. The student's behavioral data shows a clear transition from disengaged to engaged, with study time growing and distraction shrinking in a sustained and meaningful way.",
    "A struggling student is finding their footing. The improving trend reflects real effort to change academic habits, and with continued support and encouragement this student can achieve lasting improvement.",
],

# ──────────────────────────────────────────
# DISENGAGED (low everything)
# ──────────────────────────────────────────
"disengaged": [
    "Unusually low activity across all categories is detected. This may indicate offline studying not captured by the system, but it could also reflect emotional withdrawal or burnout requiring a compassionate check-in.",
    "The student shows minimal engagement with both academic and entertainment platforms. This unusual pattern may deserve a personal conversation to understand whether something is affecting their overall wellbeing.",
    "Low activity overall raises questions beyond academics. Whether this student is dealing with stress, health issues, or simply studying offline, a brief welfare check is appropriate.",
    "The data shows a student who has effectively disconnected from digital activity of all kinds. This could represent excellent offline study habits or could signal a deeper issue worth exploring with care.",
    "Something unusual is happening with this student. The extremely low usage across all categories breaks the typical pattern in a way that invites a direct conversation about how they are doing.",
],

# ──────────────────────────────────────────
# CONFLICTED (high study AND high distraction)
# ──────────────────────────────────────────
"conflicted": [
    "An unusual pattern is present here. The student is simultaneously logging high study time and high entertainment usage, suggesting either very long total screen hours or a fragmented study approach with frequent entertainment breaks.",
    "High engagement on both sides of the academic divide. This student studies a great deal but also consumes a great deal of entertainment, raising questions about focus quality during study sessions.",
    "The student appears to be active and motivated but unfocused. High study hours are encouraging, but the equally high entertainment usage may be fragmenting attention and reducing the effectiveness of study time.",
    "This behavioral profile suggests someone who works hard but also plays hard. The challenge is that extensive entertainment consumption alongside study may be undermining sleep and deep learning.",
    "Mixed data with an important nuance. The student clearly invests in academics, but the heavy entertainment usage happening alongside or in between study sessions may be limiting the depth of learning achieved.",
    "The student is burning the candle at both ends. High study time paired with high entertainment usage implies very long total screen time, which is not sustainable and may be affecting sleep and concentration.",
],

# ──────────────────────────────────────────
# YOUTUBE STUDY SPECIFIC
# ──────────────────────────────────────────
"youtube_study_positive": [
    "The student is making excellent use of YouTube as a learning tool. By directing the majority of video consumption toward educational content, they are turning a potential distraction into a valuable academic resource.",
    "Smart use of digital platforms is evident here. The student's YouTube intent being primarily educational means that even their video watching contributes to learning, boosting effective study time significantly.",
    "This student understands how to learn in the digital age. Using YouTube for education rather than passive entertainment is a sign of academic maturity and purposeful screen time management.",
    "The educational YouTube usage is a genuine strength of this student's approach. It extends effective study time beyond formal sessions and indicates a student who is intrinsically motivated to learn.",
],

"youtube_entertainment_warning": [
    "The student's YouTube usage is primarily for entertainment, which means a large block of potential study time is being converted into distraction. Redirecting even a portion of this to educational content could significantly improve outcomes.",
    "YouTube represents a missed opportunity here. With the intent being primarily entertainment, a platform that could serve as a powerful learning tool is instead functioning as another source of distraction.",
    "The entertainment-focused YouTube habit deserves attention. If even a third of this viewing time were redirected to lectures, tutorials, or educational content, the student's effective study hours would increase noticeably.",
],

# ──────────────────────────────────────────
# WEEKLY TIMEFRAME SPECIFIC
# ──────────────────────────────────────────
"weekly_strong": [
    "The weekly overview confirms strong academic discipline across the full seven-day cycle. The student is not just performing well on individual days but maintaining consistent effort throughout the entire week.",
    "Looking at the full week, this student's habits are commendably consistent. There is no evidence of weekend academic abandonment or mid-week slumps that characterize less disciplined learners.",
    "The weekly pattern reflects a student with a genuine academic routine. Study time is distributed throughout the week rather than crammed, and distraction is kept at manageable levels across all days.",
],

"weekly_volatile": [
    "The weekly data reveals significant inconsistency. While some days show strong academic engagement, others show near-complete abandonment of study in favor of entertainment, creating a boom-bust pattern.",
    "This student's weekly habits are uneven. Strong study days alternate with high-distraction days in a pattern that undermines the cumulative learning needed for deep understanding of academic material.",
    "The weekly view exposes a concerning variability. The student seems to overindulge in entertainment after periods of study, creating a cycle that prevents the consistent engagement needed for academic progress.",
],

# ──────────────────────────────────────────
# MONTHLY TIMEFRAME SPECIFIC
# ──────────────────────────────────────────
"monthly_improving": [
    "The monthly view reveals a student on an upward trajectory. Consistent improvement in study engagement over four weeks suggests a student who has made a genuine commitment to academic improvement.",
    "Looking at the full month, the positive trend is unmistakable. The student has been progressively improving their study habits week by week, and the compounding effect of this is significant.",
    "Monthly progress is real and meaningful. The student has not just had one good week but has sustained improvement across the entire month, which is a much more reliable indicator of lasting change.",
],

"monthly_declining": [
    "The monthly picture is concerning. What started as adequate academic engagement has declined progressively over four weeks, suggesting that initial motivation has faded and distractions have gradually taken over.",
    "A month-long downward trend is a serious warning sign. The student is not experiencing a one-off bad week but a sustained drift away from academic priorities that needs to be addressed promptly.",
    "The monthly data tells a story of gradual disengagement. Each week has been slightly worse than the last, and unless this trend is reversed, the student will enter the next month in a significantly weaker academic position.",
],

# ──────────────────────────────────────────
# YEARLY TIMEFRAME SPECIFIC
# ──────────────────────────────────────────
"yearly_positive": [
    "The yearly overview reveals a student who has made remarkable long-term progress. The consistent upward trend in academic engagement over many months reflects deep and lasting behavioral change.",
    "Year-long improvement of this magnitude is genuinely impressive. The student has demonstrated that they can not only change their habits but sustain that change across a full academic year.",
    "The long-term data confirms this student has fundamentally transformed their academic approach. What might have begun as a difficult period has given way to consistently strong and improving engagement.",
],

"yearly_negative": [
    "The annual view is deeply concerning. A sustained decline in academic engagement over the full year suggests systemic issues that may include motivation, mental health, or external circumstances requiring serious attention.",
    "Year-long decline in academic engagement is one of the most serious patterns in this data. This student needs comprehensive support, not just a study plan, to reverse a trend that has persisted for many months.",
    "The yearly perspective confirms a chronic problem. This is not a temporary slump but a sustained deterioration in academic habits that has been unfolding for an extended period and requires immediate and comprehensive intervention.",
],
}


def get_insight(risk: str, trend: str, timeframe: str, youtube_intent: str,
                study_class: str, distraction_class: str) -> str:
    """Pick the best insight template pool based on all features."""

    # Special cases first
    if study_class == "low" and distraction_class == "low":
        return random.choice(INSIGHTS["disengaged"])

    if study_class == "high" and distraction_class == "high":
        return random.choice(INSIGHTS["conflicted"])

    if youtube_intent == "study" and study_class in ("high", "medium"):
        if random.random() < 0.4:
            return random.choice(INSIGHTS["youtube_study_positive"])

    if youtube_intent == "entertainment" and distraction_class == "high":
        if random.random() < 0.3:
            return random.choice(INSIGHTS["youtube_entertainment_warning"])

    # Timeframe-specific
    if timeframe == "weekly":
        if study_class == "high" and random.random() < 0.3:
            return random.choice(INSIGHTS["weekly_strong"])
        if random.random() < 0.2:
            return random.choice(INSIGHTS["weekly_volatile"])

    if timeframe == "monthly":
        if trend == "positive" and random.random() < 0.35:
            return random.choice(INSIGHTS["monthly_improving"])
        if trend == "negative" and random.random() < 0.35:
            return random.choice(INSIGHTS["monthly_declining"])

    if timeframe == "yearly":
        if trend == "positive" and random.random() < 0.4:
            return random.choice(INSIGHTS["yearly_positive"])
        if trend == "negative" and random.random() < 0.4:
            return random.choice(INSIGHTS["yearly_negative"])

    # Recovery pattern
    if study_class == "low" and trend == "positive":
        return random.choice(INSIGHTS["recovering"])

    # Main risk/trend mapping
    key = f"{risk}_{trend}"
    pool = INSIGHTS.get(key)
    if pool:
        return random.choice(pool)

    # Fallback by risk only
    for k in [f"{risk}_stable", f"{risk}_positive", f"{risk}_negative"]:
        if k in INSIGHTS:
            return random.choice(INSIGHTS[k])

    return random.choice(INSIGHTS["moderate_risk_stable"])


def classify_study(r):
    return "high" if r >= 0.55 else ("medium" if r >= 0.30 else "low")

def classify_distraction(r):
    return "high" if r >= 0.55 else ("medium" if r >= 0.25 else "low")

def classify_trend(slope):
    return "positive" if slope > 0.01 else ("negative" if slope < -0.01 else "stable")


def generate_sample(timeframe: str) -> dict:
    scale = {"daily": 1, "weekly": 7, "monthly": 30, "yearly": 365}[timeframe]

    instagram  = round(random.uniform(0, 120) * scale, 1)
    youtube    = round(random.uniform(0, 150) * scale, 1)
    snapchat   = round(random.uniform(0, 90)  * scale, 1)
    netflix    = round(random.uniform(0, 120) * scale, 1)
    study_app  = round(random.uniform(0, 180) * scale, 1)
    offline    = round(random.uniform(0, 240) * scale, 1)

    youtube_intent = random.choices(
        ["study", "entertainment", "balanced"],
        weights=[0.25, 0.45, 0.30]
    )[0]

    if youtube_intent == "study":
        yt_study, yt_ent = youtube * 0.80, youtube * 0.20
    elif youtube_intent == "entertainment":
        yt_study, yt_ent = youtube * 0.10, youtube * 0.90
    else:
        yt_study, yt_ent = youtube * 0.40, youtube * 0.60

    social_m   = instagram + snapchat
    ent_m      = netflix + yt_ent
    study_m    = study_app + offline + yt_study
    total_m    = social_m + ent_m + study_m

    if total_m == 0:
        total_m = 1

    study_ratio      = study_m / total_m
    distraction_ratio = (social_m + ent_m) / total_m
    yearly_slope     = random.gauss(0, 0.04)
    monthly_vol      = abs(random.gauss(0.05, 0.03))
    weekly_mean      = study_ratio + random.gauss(0, 0.08)

    s_class = classify_study(study_ratio)
    d_class = classify_distraction(distraction_ratio)
    t_class = classify_trend(yearly_slope)

    if s_class == "high" and d_class == "low":
        risk = "low_risk"
    elif s_class == "low" and d_class == "high":
        risk = "high_risk"
    else:
        risk = "moderate_risk"

    score = study_ratio * 50 - distraction_ratio * 30 + yearly_slope * 100
    if score >= 25:    perf = "excellent"
    elif score >= 10:  perf = "good"
    elif score >= 0:   perf = "average"
    elif score >= -10: perf = "below_average"
    else:              perf = "poor"

    if s_class == "high" and t_class == "positive":    motiv = "high_achiever"
    elif s_class == "high" and t_class == "stable":    motiv = "consistent_performer"
    elif s_class == "medium" and t_class == "positive": motiv = "rising_star"
    elif s_class == "medium" and t_class == "stable":  motiv = "steady_learner"
    elif s_class == "low" and t_class == "positive":   motiv = "recovering_student"
    elif s_class == "low" and t_class == "negative":   motiv = "at_risk_student"
    else:                                               motiv = "needs_attention"

    insight = get_insight(risk, t_class, timeframe, youtube_intent, s_class, d_class)

    wm_label = "strong" if weekly_mean > 0.5 else "weak"
    vol_label = "high" if monthly_vol > 0.05 else "low"

    context = (
        f"timeframe {timeframe} "
        f"study_ratio {s_class} "
        f"distraction_ratio {d_class} "
        f"weekly_mean {wm_label} "
        f"monthly_volatility {vol_label} "
        f"yearly_trend {t_class} "
        f"youtube_intent {youtube_intent} "
        f"risk_level {risk} "
        f"performance {perf} "
        f"motivation {motiv}"
    )

    return {
        "timeframe": timeframe,
        "instagram_minutes": instagram,
        "youtube_minutes": youtube,
        "snapchat_minutes": snapchat,
        "netflix_minutes": netflix,
        "study_app_minutes": study_app,
        "offline_study_minutes": offline,
        "youtube_intent": youtube_intent,
        "study_minutes": round(study_m, 1),
        "social_minutes": round(social_m, 1),
        "entertainment_minutes": round(ent_m, 1),
        "total_minutes": round(total_m, 1),
        "study_ratio": round(study_ratio, 4),
        "distraction_ratio": round(distraction_ratio, 4),
        "weekly_mean": round(weekly_mean, 4),
        "monthly_volatility": round(monthly_vol, 4),
        "yearly_trend_slope": round(yearly_slope, 4),
        "study_ratio_class": s_class,
        "distraction_class": d_class,
        "trend_class": t_class,
        "risk_level": risk,
        "performance_label": perf,
        "motivation_tag": motiv,
        "input_context": context,
        "insight": insight,
        "text": context + " insight " + insight,
    }


def main():
    os.makedirs("data", exist_ok=True)

    TOTAL = 100_000
    per_tf = TOTAL // 4   # 25,000 per timeframe

    print("=" * 60)
    print(f"STEP 1 — Generating {TOTAL:,} Training Samples")
    print("=" * 60)

    all_records = []
    for tf in ["daily", "weekly", "monthly", "yearly"]:
        print(f"  Generating {per_tf:,} samples for: {tf} ...")
        for _ in range(per_tf):
            all_records.append(generate_sample(tf))

    df = pd.DataFrame(all_records).sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv("data/raw_dataset.csv", index=False)

    print(f"\n  Saved -> data/raw_dataset.csv  shape={df.shape}")
    print(f"\n  Risk distribution:")
    print(df["risk_level"].value_counts().to_string())
    print(f"\n  Insight unique count: {df['insight'].nunique():,}")
    print(f"  (higher = more variety = better training)")
    print(f"\n  Step 1 Complete! Run: python step2_feature_engineering.py")


if __name__ == "__main__":
    main()
