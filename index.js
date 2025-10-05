import { HumanMessage } from "@langchain/core/messages";
import { MessagesAnnotation, StateGraph } from "@langchain/langgraph";
import readline from "node:readline/promises";
import { ChatGroq } from "@langchain/groq";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { TavilySearch } from "@langchain/tavily";
import { MemorySaver } from "@langchain/langgraph";


const checkpointer = new MemorySaver();


const webSearchTool = new TavilySearch({
    maxResults: 3,
    topic: 'general',
});
// initialise tool
const tools = [webSearchTool];
const toolNode = new ToolNode(tools);

// initialize groq (llm)
const llm = new ChatGroq({
  model: "openai/gpt-oss-120b",
  temperature: 0,
  maxTokens: undefined,
  maxRetries: 2,
}).bindTools(tools); // bind tools to llm

async function callModel(state) {
  console.log("calling llm....");
  const response = await llm.invoke(state.messages);

  return { messages: [response] };
}

function shouldContinue(state) {
    const lastMessage = state.messages[state.messages.length - 1];
    // console.log("state ", state);
    if (lastMessage.tool_calls.length>0) {
        return 'tools';
    }

    return '__end__'
}

// build graph
const workflow = new StateGraph(MessagesAnnotation)
  .addNode("agent", callModel)
  .addNode("tools", toolNode) // add tool node
  .addEdge("tools", "agent") // connect tool node back to agent
  .addEdge("__start__", "agent")
  .addConditionalEdges("agent",shouldContinue);

//compile graph
const app = workflow.compile({checkpointer});

async function main() {
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });
  while (true) {
    const userInput = await rl.question("You: ");
    if (userInput.toLowerCase() === "exit") {
      break;
    }
    //invoke graph
    const finalState = await app.invoke({
      messages: [{ role: "user", content: userInput }],},
      {configurable: {thread_id: 'chat1'}
    });
    console.log("You Said: ", userInput);
    // console.log('Final state ',finalState) -> will contain all states and data
    const lastMessage = finalState.messages[finalState.messages.length - 1];
    console.log("AI: ", lastMessage.content);
  }

  rl.close();
}

main();
