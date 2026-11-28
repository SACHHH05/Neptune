# Neptune top-p 0.9 generation experiment

## Settings and reproduction

The checkpoint was `checkpoints/scale_100k/best.pt` at step 5,100 (SHA-256 `da9b6996a9c1d75d4b4b9da2d8f9704237aa3c1fa4b3d7506f31467b01dac443`). Generation used CPU, evaluation mode, no gradients, the saved tokenizer, temperature 0.8, latest 256 context tokens, and at most 128 new tokens. The only decoding change from the recorded 100k baseline was top-p 0.9; default top-p 1 leaves sampling unrestricted. The five openings and seeds 42, 43, and 44 came from `generation-comparison-10k-vs-100k.md`. `torch.manual_seed(seed)` was reset before every case. Each output below includes its prompt. The new-token count excludes a sampled `<|endoftext|>` ID. The runner captured every sampled ID to distinguish end-token stops from limit hits.

Run one case from the project root with the recorded opening and seed, explicitly on CPU:

```sh
.venv/bin/python - 'One morning, a small bear woke up to find' 42 <<'PYTHON'
import sys, torch
from tokenizers import Tokenizer
from generate import generate
from model import NeptuneModel
model = NeptuneModel().eval()
model.load_state_dict(torch.load('checkpoints/scale_100k/best.pt', map_location='cpu', weights_only=True)['model'])
tokenizer = Tokenizer.from_file('tokenizer/tokenizer.json')
torch.manual_seed(int(sys.argv[2]))
print(generate(model, tokenizer, sys.argv[1], 128, 0.8, 'cpu', top_p=0.9))
PYTHON
```

The same runner was called for all five recorded openings and all three seeds. It wrapped `torch.multinomial` only to record sampled IDs and stop reasons. The default generation path, both with top-p omitted and with top-p 1, exactly reproduced the existing bear-opening seed-42 baseline output before the candidate run.

## Rubric and predeclared decision

Subject means the opening character, object, or situation remains relevant. Repetition flags conspicuous recycled wording. Malformed flags clearly fused or invented words, excluding plausible names and ordinary grammar errors. Resolved requires a coherent outcome for the opening situation; an end marker or closing phrase alone does not count. The top-p candidate passes only with at least 3/15 resolutions, at least 3/15 subject-continuous samples, at most 4/15 repeated, at most 6/15 malformed, and no stop before 10 new tokens.

## Results

| Setting | Samples | End token | Limit hit | Subject | Repetition | Malformed | Resolved | Stops before 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unrestricted, temperature 0.8 | 15 | 12 | 3 | 2 | 4 | 6 | 0 | 0 |
| Top-p 0.9, temperature 0.8 | 15 | 8 | 7 | 2 | 9 | 1 | 0 | 1 |

The top-p run had 0/15 sensible resolutions, 2/15 subject-continuous samples, 9/15 with repeated wording, 1/15 with a malformed word, and one stop before 10 new tokens (caterpillar, seed 43, after four tokens). It fails the resolution, subject, repetition, and early-stop requirements. It meets only the malformed-word cap. Trimming the low-probability tail did not improve story continuity or endings on this panel; unrestricted top-p 1 remains the better supported default.

The two subject-positive bear outputs are borderline: the bear remains in view, but neither answers what it woke to find. The seed-43 bear sample briefly returns to a teddy bear, yet shifts the plot to Max the bird and is scored subject “no.” The grandpa seed-44 sample opens a chest, but then replaces Grandpa with Jake; keeping one related object is insufficient for subject continuity. Repetition calls such as the repeated “bear” at seed 44 and “big box” at grandpa seed 44 are subjective. “Meball” at grandpa seed 42 is the one clear fused word. Fifteen paired outputs and one reader limit how broadly these judgments apply.

## Every matched output

Flags are subject / repetition / malformed / resolved. Baseline flags and outputs are transcribed from the existing 100k report; candidate flags use the same rubric.

### 1. One morning, a small bear woke up to find · seed 42

**Unrestricted:** end-of-text, 31 new tokens; flags yes/no/no/no

```text
One morning, a small bear woke up to find a big, but he was very happy. The bear was so strong and had a big smile on the ground. He loved his picnic and every day.
```

**Top-p 0.9:** end-of-text, 31 new tokens; flags yes/no/no/no

```text
One morning, a small bear woke up to find a big, but he was very happy. The bear was so strong and had a big smile on the ground. He loved his picnic and every day.
```

### 1. One morning, a small bear woke up to find · seed 43

**Unrestricted:** end-of-text, 100 new tokens; flags no/no/yes/no

```text
One morning, a small bear woke up to find out what it could do.

When its home, the dog got scared and ran towards her to him, and told him to bend maze. At first, they opened with a lot of fun day. They were all very happy.

When they got home, the smart man took turns to see them, feeling happy and grateful for the dog. Soon they played with the beggenge. The man smiled and said he knew that it was only a good sister.
```

**Top-p 0.9:** limit, 128 new tokens; flags no/yes/no/no

```text
One morning, a small bear woke up to find out what it could do.

When it was time for a walk, he saw a little boy playing with his teddy bear. He wanted to see what was inside, so he ran to a big bird on top.

His friend, a big, a friendly bird named Max. Max, he was very happy and excited to see him. He said "Look at your friend, you can have someone else. It's fun! You have to wait and play with you and eat."

Max was happy. He said, "OK, let's go home." Max smiled and said, "Thank you, Max.
```

### 1. One morning, a small bear woke up to find · seed 44

**Unrestricted:** end-of-text, 22 new tokens; flags yes/no/no/no

```text
One morning, a small bear woke up to find the bear.

Inside its home. He jumped up and down, and he had a fun day.
```

**Top-p 0.9:** limit, 128 new tokens; flags yes/yes/no/no

```text
One morning, a small bear woke up to find the bear.

"Wow, look at this pipe tree!" the bear said. "It is my bravery!"

The bear nodded. "You can't wait for you, it's a good thing to be nice. Let's play with it!"

The bear was sad and said, "Yes, I can help you."

The two of course, the bear and the bear started to play in the sky. But the bear did not move. He stopped and thought it would be fun. He said, "I have a dream. I should be a game today."

The monster looked
```

### 2. On the first day of school, Maya wanted to · seed 42

**Unrestricted:** limit, 128 new tokens; flags no/no/yes/no

```text
On the first day of school, Maya wanted to try some, but everyone else, all the nucks and the magician rusters were the best of friends.

One day, the two friends decided to march around and show them their new toys. They said goodbye to their musicians, and they kept going with their friends. They said goodbye and kept catch their lunch, and from the way together.

They looked at the young man and nodded and said, "Mark! Maybe you do not do what you can have," he didn't know. It is very special. He said. And he must forget to jump and play again.


```

**Top-p 0.9:** end-of-text, 50 new tokens; flags no/yes/no/no

```text
On the first day of school, Maya wanted to try some, but her parents were happy. The sun was so much and had lots of fun playing with happiness.

One day, Emily and the two friends were playing together. They were having fun playing together. They had a great time.
```

### 2. On the first day of school, Maya wanted to · seed 43

**Unrestricted:** end-of-text, 121 new tokens; flags no/yes/yes/no

```text
On the first day of school, Maya wanted to study and before she used.

When she arrived, she arrived at her mum, she found an old meniscutomes. She was taken herself in her room, with a bow.

She pressed a picture of paper and put it on the floor. She was so excited and cried. She jumped out to her mum for her bag and asked her mum, "What are you doing doing?"

Her mum smiled and they both got to bed. Lily was happy to have such a special box of fun day, so and she watched her room with her new friend.
```

**Top-p 0.9:** end-of-text, 37 new tokens; flags no/no/no/no

```text
On the first day of school, Maya wanted to go to the beach.

The two friends tried to hop around the pond and were both so much fun, and they were very happy to have found the fish in the ocean.
```

### 2. On the first day of school, Maya wanted to · seed 44

**Unrestricted:** end-of-text, 98 new tokens; flags no/no/yes/no

```text
On the first day of school, Maya wanted to go to play with his friends. He thought about his friends were the best day. The friends were very happy to have a new friend. Beth was so excited to see them and play together, but they could see all over the big.

So, the oler woke up the playground and said goodbye to him out. He was sad, and played with his friends and laughed. In the end, she was very happy. He was always so happy to have learned.
```

**Top-p 0.9:** limit, 128 new tokens; flags no/yes/no/no

```text
On the first day of school, Maya wanted to go to play with his friends. He thought about his friends were the best day. The friends were very happy to have a new friend. They would play in the park and always had lots of fun.

One day, the best friend, a little boy named Tim went to the park. He saw a big brown bug. He was curious. He saw a big tree and wanted to climb. So, Tim went to the tree and saw a big tree. He picked it up and made a big bridge. He thought it would be so yummy! He was very happy and wanted to help him, so he showed his friend how
```

### 3. Deep in the garden, a caterpillar dreamed of · seed 42

**Unrestricted:** limit, 128 new tokens; flags no/no/no/no

```text
Deep in the garden, a caterpillar dreamed of a banana, but everyone else.

One sunny day, the man saw a big open mouse at the park. It was a big snake. It had a big smile. He wanted to go and he went to invite.

But then, the man was so scared that he got to the truck. He kept catch it. But then, suddenly, he noticed something strange in the pond. It had a lock in his pocket. He said, "I do not know where I can have it!" The old man smiled and said, "Yes, I will be my friends." He learned that though the world did not
```

**Top-p 0.9:** end-of-text, 30 new tokens; flags no/no/no/no

```text
Deep in the garden, a caterpillar dreamed of a banana, but it made him happy. The sun was so strong and had lots of fun games. Everyone was happy to have a good day.
```

### 3. Deep in the garden, a caterpillar dreamed of · seed 43

**Unrestricted:** end-of-text, 47 new tokens; flags no/no/no/no

```text
Deep in the garden, a caterpillar dreamed of them - before this story is important for him.â€

So Sammy and his two went to the park and found a golden toy master and a new friend. Ben loved the motor and the animals with his friends.
```

**Top-p 0.9:** end-of-text, 4 new tokens; flags no/no/no/no

```text
Deep in the garden, a caterpillar dreamed of them and juice.
```

### 3. Deep in the garden, a caterpillar dreamed of · seed 44

**Unrestricted:** end-of-text, 49 new tokens; flags no/no/no/no

```text
Deep in the garden, a caterpillar dreamed of properly than her journey. But she couldn't get her turn up and ran back home.

Finally, she was happy to have fun and she smiled. From that day on, Betty loved to see all the friendly clouds.
```

**Top-p 0.9:** limit, 128 new tokens; flags no/yes/no/no

```text
Deep in the garden, a caterpillar dreamed of properly to relax.

One day, the old man and the man had a fun day. He went to the woods and found some amazing things. He found some milk, and and it was a big, fluffy shape. The man was very happy and couldn't wait to take the apple and he wanted to play with.

He was so happy. He and excited to build the kitchen. He took his car back to his parents and used it to a new car to eat. They were having so much fun. The man was very happy with his toys, but he was always very much to play with his friends
```

### 4. On a rainy afternoon, Grandpa opened · seed 42

**Unrestricted:** end-of-text, 45 new tokens; flags no/no/no/no

```text
On a rainy afternoon, Grandpa opened it and said, "Thank you all the nation are going to each other."

The woman was so happy that she had helped her hard smile and had lots of fun things like this day and now their friends.
```

**Top-p 0.9:** limit, 128 new tokens; flags no/yes/yes/no

```text
On a rainy afternoon, Grandpa opened it and said, "Thank you for helping meball with my little bird!"

Monan was so happy to have lots of fun. She had a big smile and a little bit of fun. She was so happy to have a new friend and her friend. 

The sun was so happy, and the caterpillar gave it a gift and a big hug. She thanked the bird for being so much. Everyone in the sky, and with the little birdhouse. 

One day, Mike was in the sky. She was feeling happy and she wanted to see the bird friend to give her friend. She was
```

### 4. On a rainy afternoon, Grandpa opened · seed 43

**Unrestricted:** end-of-text, 121 new tokens; flags no/yes/yes/no

```text
On a rainy afternoon, Grandpa opened them - Peter had used.

When they arrived, they had lots of fun. Now they were able to try to play with it. 

And, Jane and Mdy and the two of the animals were leaving and secrets. Jane was so happy to have a new friend. So they both went back to the park every day and found a new stick and they played with their toys. 

From then on, Jane would never forget the lesson. She would always and every day, the big storm of pretty colors and became best friends and she learned to always be kind to do.
```

**Top-p 0.9:** end-of-text, 109 new tokens; flags no/no/no/no

```text
On a rainy afternoon, Grandpa opened them and juice. He was very happy and very excited.

So Sammy and his mom walked to the park and told him to bending to use. Timmy was very proud of him and said he was okay. He gave them a kiss and put their friends and they went outside.

After a while, a girl named Lily went to the park with her mom. She saw a bird with a branch. The bird was very happy and they played together. They played and had a great time at the bird. The end.
```

### 4. On a rainy afternoon, Grandpa opened · seed 44

**Unrestricted:** end-of-text, 100 new tokens; flags no/no/no/no

```text
On a rainy afternoon, Grandpa opened the chest.

Inside, Joe saw a big yellow tree in the middle of his tree. He was happy he wanted to know what Beth was. He was so excited and looked at the tree, and he couldn't be able to sit on it.

Bob felt very sad. He was so sad that he went to the party. He had played with his friends and laughed. He couldn't believe it. The deer felt much happier to play with.

The end.
```

**Top-p 0.9:** limit, 128 new tokens; flags no/yes/no/no

```text
On a rainy afternoon, Grandpa opened the chest.

One day, Jake and his mommy were playing in the park. Suddenly, he saw a big box in the park. He was so excited to see what was inside! He wanted to watch the box so he grabbed the tower, but he couldn't find it. He was so excited he wanted to be out to see what it was. He put on the floor and took it to his mommy. 

When they got home, he noticed that there was a big surprise for him to help. He said "It's okay, we can find it!" 

So he got to a peek with a long
```

### 5. At the edge of the sea, a little boat was about to · seed 42

**Unrestricted:** end-of-text, 124 new tokens; flags no/yes/no/no

```text
At the edge of the sea, a little boat was about to get some special food. 

He went up in his tree and went for a walk. He had so much fun making his picnic. He could not paint on the rest of the boat anymore, and he was being so happy. He said he could always find new things to look at his friends. 

The queen kept catching around, and from then on, and they rode the lake. They were all so much but they had a wonderful time! The other died the boat was surprised and they all didn't stop playing anymore, and he would never read. And he was so proud of himself.
```

**Top-p 0.9:** limit, 128 new tokens; flags no/yes/no/no

```text
At the edge of the sea, a little boat was about to get some special food. 

He went up with his big smile and soon he felt so tired, he forgot all of his toys. He could not have a big smile on his face. 

One day, he decided to go to the beach and find new things to look at his friends. He asked him why he was there. But then he felt sad and sad. He wanted to build a big fish with his sword. 

The lion went to take a step and then went to the park. The other animals and saw him and he was sad. He asked him he needed to jump for his friend, but he
```

### 5. At the edge of the sea, a little boat was about to · seed 43

**Unrestricted:** end-of-text, 68 new tokens; flags no/yes/no/no

```text
At the edge of the sea, a little boat was about to studying before. He felt very happy and very excited.

So Sammy and his two walked down and down and found a golden inside. But he was sad and couldn't wait to try to stay calm with it.

Amy ran home with his friends and they all never played together. They were proud of him again.
```

**Top-p 0.9:** end-of-text, 61 new tokens; flags no/no/no/no

```text
At the edge of the sea, a little boat was about to go and see what was.

When it was done, the rabbit hopped away, the rabbit saw the worm and told it was very much. But the owl had to go away with the motor.

The moral of the story is that sometimes things can still be nice and never be obedient.
```

### 5. At the edge of the sea, a little boat was about to · seed 44

**Unrestricted:** limit, 128 new tokens; flags no/no/yes/no

```text
At the edge of the sea, a little boat was about to go to the river. The little girl saw a big, strong cat, and a mouse. She wanted to race with her friends, but Beth was too small to play with her. Every day, the cat would sit on the big adventure, but she only wanted to go up on her room.

One day, the girl was playing. She saw a big tree and her cat. The cat was very sad. The girl asked her mom if she could be okay. She said she wanted to be a good idea. She said she could go to bed. She took the firefip out to a big bowl of paper
```

**Top-p 0.9:** end-of-text, 108 new tokens; flags no/yes/no/no

```text
At the edge of the sea, a little boat was about to go to the river. The little girl saw a big, strong cat, and a mouse. She wanted to play with her friends, but she did not want to run around.

So, she decided to see some cookies and make somebody happy. She would have fun with her friends. She was so happy and happy.

The little girl was glad that she had learned a wonderful idea. She decided to learn new things. She was always so many ways to ask her mom. She didn't have a snack anymore.
```
