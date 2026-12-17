self.onmessage = async ({data}) => {
  try {
    const tracks = await StudioAudio.render(data.lines, data.melody);
    self.postMessage({tracks});
  } catch (error) {
    self.postMessage({error: error.message});
  }
};
