My ultimate objective is to write an app for the people with dementia or Alzheimer. As they walk wearing something like meta-glass videos will be sampled and stored. It will be analyzed by my server for two things: 1) what is happening in the video 2) what known faces are there. Now the Alzheimer person can later ask the phone app, did I take medicine? or who am I looking at now?

Clearly this is a multi-step development. My crrent focus will be following:
1. From a video stream (we shall use file initially), sample small number of frames analyze with VideoLLM and store what is happening in that video with time-stamp.
2. Identify known faces in the video with Convolution Network (eg InSightFace) and VideoLLM and keep a note of them.
3. Merge those two things make a summary of action and actors (people) every five minutes - compact to longer boundary if there is not much change in the scene.

I identified following tasks for doing the POC for the core engine:
1. Start making small chunk of video sampling say, every 10 seconds.
2. Feed that video to OpenRouter google/gemma-4-26b-a4b-it:free to get a short action-description with time-stamp in that video.
3. Take even more sparse sample from that video, say every 30 seconds to match against locally stored faces - InsightFace may be. Optionally later will consider seding to VideoLLM. But for now will record the matching names (of actors) with time-stamp.
4. Combine the action and actor description over say, 5 minutes and use LLM like nvidia/nemotron-3.5-lightning:free to have a short story. If the story is very similar to previous 5 minutes combine. Store these stories to answer questions.
5. Test answering questions based on the saved stories using nvidia/nemotron-3.5-lightning:free. Or for now, we shall ask the gemini to answer based on the saved doc.


Phases of POC:
1. Video describe =  1 and 2
2. Image finder and combine = 3 and 4




