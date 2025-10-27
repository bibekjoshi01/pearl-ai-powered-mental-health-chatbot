import { createSlice } from "@reduxjs/toolkit";

const chatSlice = createSlice({
  name: "chat",
  initialState: {
    messages: [],
    isThinking: false,
  },
  reducers: {
    addUserMessage: (state, action) => {
      state.messages.push({
        id: Date.now(),
        role: "user",
        content: action.payload,
      });
      state.isThinking = true;
    },
    addBotMessage: (state, action) => {
      state.messages.push({
        id: Date.now(),
        role: "assistant",
        content: action.payload,
      });
      state.isThinking = false;
    },
    pauseThinking: (state) => {
      state.isThinking = false;
    },
  },
});

export const { addUserMessage, addBotMessage, pauseThinking } =
  chatSlice.actions;
export default chatSlice.reducer;
