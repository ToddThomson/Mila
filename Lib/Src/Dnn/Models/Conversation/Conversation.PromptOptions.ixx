/**
 * @file Conversation.PromptOptions.ixx
 * @brief What a prompt is rendered with besides its history: template variables and tools.
 */

export module Dnn.Models.Conversation.PromptOptions;

import std;
import Dnn.TensorTypes;

namespace Mila::Dnn::Conversation
{
    /**
     * @brief The settings a protocol renders a prompt with.
     */
    export struct PromptOptions
    {
        /// Template variables by the template's own names. A variable not set takes the template's
        /// default; a name or value the template does not accept is refused (Protocol::templateVariables).
        std::map<std::string, std::string> template_variables;

        /// The tools offered, as a JSON array of OpenAI-style function schemas. Each template
        /// declares them its own way; empty or `[]` offers none.
        std::string tools_json;

        /// The most positions a picture may take, as the loaded model's plan says (Deployment::Plan::largestImageTokens). Zero
        /// is the model's normal size. A model that reads every picture at one size does not look at it.
        dim_t largest_image_tokens{ 0 };
    };
}
