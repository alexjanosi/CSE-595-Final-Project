import pandas as pd

stages_of_grief = {
    "denial": [
        "can't believe", "not true", "impossible", "no way",
        "this isn't happening", "unreal", "must be wrong", "fake",
        "mistake", "this is fine", "not real", "refuse to accept", "denying",
        "it isn't true", "can't accept", "makes no sense"
    ],
    "anger": [
        "why", "it's not fair", "angry", "mad", "hate", "blame",
        "so unfair", "furious", "how dare", "i hate this", "rage",
        "so mad", "i'm livid", "this is wrong", "feel betrayed",
        "want to scream", "not okay", "unjust", "so upset", "sick of this"
    ],
    "bargaining": [
        "if only", "what if", "maybe", "please", "i promise",
        "let me", "just one", "i'll do anything", "give me",
        "can i", "make it stop", "i wish", "can change", "one more",
        "should have", "could have", "another chance", "fix it", "wish for"
    ],
    "depression": [
        "sad", "hopeless", "tired", "lost", "nothing matters",
        "broken", "feel empty", "want to cry", "no energy", "so alone",
        "no point", "so drained", "can’t handle", "so hopeless",
        "no joy", "everything is dark", "i'm worthless", "feel numb", "can't go on"
    ],
    "acceptance": [
        "ready", "move on", "come to terms", "accept", "it's okay",
        "made peace", "feel calm", "it's fine", "part of life",
        "let it be", "this is life", "okay now", "i'm prepared",
        "facing reality", "feel resolved", "can live with", "it's normal", "feel settled"
    ]
}

valid_contexts = [
    "afraid", "angry", "annoyed", "anxious", "apprehensive", "ashamed",
    "devastated", "disappointed", "furious", "nostalgic", "prepared",
    "sad", "sentimental", "terrified"
]


def classify_text(text):
    text = text.lower()

    for stage, keywords in stages_of_grief.items():
        for keyword in keywords:
            if f'{keyword} ' in text:
                return stage

    return 'unknown'


for name in ['train', 'valid', 'test']:
    data = pd.read_csv(f'empatheticdialogues/{name}.csv', on_bad_lines='skip')

    data = data[data['context'].isin(valid_contexts)]

    data['stage'] = data['prompt'].apply(classify_text)

    data = data[data['stage'] != 'unknown']
    data.rename(columns={'prompt': 'text'}, inplace=True)
    data = data[['text', 'stage']]

    data.to_csv(f'preprocessed_{name}.csv', index=False)
