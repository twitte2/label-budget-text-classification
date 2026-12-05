# Error analysis (largest training size per method, seed 0)


## TF-IDF + LR (n=50,000)  (errors: 345 / 2,000)

- true **Credit reporting** -> predicted **Debt collection**: 67
- true **Debt collection** -> predicted **Credit reporting**: 38
- true **Credit reporting** -> predicted **Credit card**: 33

Examples of the most common confusion:

> Received letter from XXXX dated XX/XX/2019 advising Me to select courses and advising Me that, My Financial Aide Letter was received and that, I had {$350.00} in XXXX XXXX. I enrolled in XXXX XXXX : Online class, Perspectives in History which I dropped as, I was unable to receive assistance from the Instructor. I did not receive any response back regarding the dropped class, not notice if payment  ...

> I requested in XX/XX/year> to validate all debt that was incurred and no response was given. ...

> I AM ONLY LIABLE FOR THIS DEBIT WITH XXXX XXXX CO, AND I DO NOT HAVE A CONTRACT WITH XXXX COLLECTIONS. THEY DID NOT PROVIDE ME WITH THE ORIGINAL CONTRACT AS I REQUESTED. I CONTACTED THE ORIGINAL CREDITOR, AND I SETTLED THE AMOUNT WITH XXXX XXXX AND PAID THEM IN FULL. THEY AGREED TO REMOVE THE COLLECTION ACCOUNT FROM MY CREDIT REPORTS FROM THE THREE CREDIT BUREAUS. I BELIEVE THAT CCS COLLECTIONS AR ...


## SVD + LightGBM (n=50,000)  (errors: 378 / 2,000)

- true **Credit reporting** -> predicted **Debt collection**: 58
- true **Debt collection** -> predicted **Credit reporting**: 54
- true **Credit reporting** -> predicted **Credit card**: 26

Examples of the most common confusion:

> So I opened a money line Account did not. I think I maybe received {$100.00} anyways but it then therefore paid that back and here maybe a year later now I check my credit report and it states that I have a {$500.00} charge off but then it was only charged off or claim charge off. It was late 30 days and then it was went straight to charge off and since then Ive tried to get up with the company mu ...

> I requested in XX/XX/year> to validate all debt that was incurred and no response was given. ...

> I AM ONLY LIABLE FOR THIS DEBIT WITH XXXX XXXX CO, AND I DO NOT HAVE A CONTRACT WITH XXXX COLLECTIONS. THEY DID NOT PROVIDE ME WITH THE ORIGINAL CONTRACT AS I REQUESTED. I CONTACTED THE ORIGINAL CREDITOR, AND I SETTLED THE AMOUNT WITH XXXX XXXX AND PAID THEM IN FULL. THEY AGREED TO REMOVE THE COLLECTION ACCOUNT FROM MY CREDIT REPORTS FROM THE THREE CREDIT BUREAUS. I BELIEVE THAT CCS COLLECTIONS AR ...


## DeBERTa-v3-base (n=50,000)  (errors: 352 / 2,000)

- true **Credit reporting** -> predicted **Debt collection**: 72
- true **Debt collection** -> predicted **Credit reporting**: 38
- true **Credit reporting** -> predicted **Credit card**: 36

Examples of the most common confusion:

> am writing to express my extreme frustration and utter disgust after discovering that the following companvis have reported charge offs ) on my consumer report : List the account names and account numbers i According to the IRS, when a debt is charged off by a creditor, it means the creditor has given up on attempting to collect the debt and has declared it as a loss for tax purposes. When a credi ...

> I requested in XX/XX/year> to validate all debt that was incurred and no response was given. ...

> This collection ( attached ) appeared on my credit in XX/XX/XXXX. It states that I opened this account recently, which is incorrect because I have been living in my current address since XXXX of XXXX AND have not subscribed with any " XXXX XXXX. I can prove that I have been subscribed with XXXX since then XX/XX/XXXX. I am not aware of any XXXX company. See reporting attached that I obtained from m ...


## QLoRA Qwen2.5-0.5B (n=10,000)  (errors: 331 / 2,000)

- true **Debt collection** -> predicted **Credit reporting**: 88
- true **Credit card** -> predicted **Credit reporting**: 31
- true **Credit reporting** -> predicted **Credit card**: 21

Examples of the most common confusion:

> No. XXXX. The matter is reported to the authorities. United States Department of Education, get these perjurious panhandling frauds out of my inboxes. XXXX XXXX XXXX XXXX XXXXXXXX XXXX, XXXX All Rights Reserved XXXX XXXX XXXX XXXX, XXXX XXXX, NV XXXX XXXX : XXXX ( XXXX ) XXXX Email : XXXX All communications logged as harassment spam and forwarded to the appropriate agency, department, institution, ...

> Us bank is reporting an account opened in XX/XX/22. It is not my account. They said it associated XXXX XXXX XXXX XXXX credit card which Ive never had any credit cards with XXXXXXXX XXXX Numerous attempts requesting proof have been sent to credit bureaus and the companies involved. This account is a result of identity theft. Numerous ftc reports have been made ...

> XXXX XXXX XXXX XXXX XXXX XXXX XXXX, State, Zip ] XXXX [ Phone Number ] [ Date ] Fleet Response XXXX XXXX XXXX XXXX. XXXX, OH XXXX Phone : XXXX Re : Dispute of Account # XXXX ( Previously : Paragon Subrogation Services ) Subject : Notice of Intent to Pursue Legal Action for Non-Compliance and Erroneous Reporting Dear Sir/Madam, I am writing to express my deep concern regarding inaccuracies in my cr ...


## Zero-shot Qwen2.5-3B  (errors: 566 / 2,000)

- true **Debt collection** -> predicted **Credit reporting**: 103
- true **Credit reporting** -> predicted **Credit card**: 93
- true **Credit reporting** -> predicted **Mortgage**: 47

Examples of the most common confusion:

> In XXXX of XXXX, I applied for medical hardship application with XXXX XXXX, the original creditor of my XXXX debt. My application was submitted and on my next bill, there was no longer {$3000.00} on my bill. Today on XXXX i received a notice that a collections has shown up on my credit report from Medical Business Bureau XXXX I have never received any written communication or even calls/voicemails ...

> I wasnt notified about debt no phone calls no letters nothing from southwest credit systems but somehow ending up on my credit report. I do not have a contract with them never did. I think its unfair to consumers that companys can just add debts to your credit reports without notifying you about it. It should be laws against this practice.i didnt receive a debt validation letter from company sayin ...

> Wakefield and associates reports on my credit that I owe them money from XXXX XXXXXXXX XXXX. The say that in 2020 I took an ambulance ride. XXXX XXXX VA XXXX and only use VA XXXX. Ive never taken an ambulance ride. This is fraud! ...

