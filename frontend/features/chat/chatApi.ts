import { createApi, fetchBaseQuery } from "@reduxjs/toolkit/query/react";

export const chatApi = createApi({
  reducerPath: "chatApi",
  baseQuery: fetchBaseQuery({
    baseUrl: "http://localhost:8000/api", // FastAPI base URL
  }),
  endpoints: (builder) => ({
    getConversations: builder.query({
      query: () => "/conversations",
    }),

    sendMessage: builder.mutation({
      query: (text) => ({
        url: "/chat",
        method: "POST",
        body: { query: text },
      }),
    }),
  }),
});

// Hooks generated automatically by RTK Query
export const { useGetConversationsQuery, useSendMessageMutation } = chatApi;
