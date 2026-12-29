# Veyra for Visual Studio Code

This local extension adds syntax highlighting, bracket matching, line comments and snippets for `*.vey` files. It contains no executable extension code. Use the Veyra CLI to check or run programs.

## Install locally

Copy the entire `editors/vscode` folder to your VS Code extensions directory and name the copy `veyra.language-veyra-0.2.0`. On macOS or Linux, run these commands from the project root.

```sh
mkdir -p "$HOME/.vscode/extensions/veyra.language-veyra-0.2.0"
cp -R editors/vscode/. "$HOME/.vscode/extensions/veyra.language-veyra-0.2.0/"
```

On Windows, place the copy in `%USERPROFILE%\.vscode\extensions`. In either case, `package.json` should sit directly inside `veyra.language-veyra-0.2.0`.

Run **Developer: Reload Window** in the Command Palette. Open a new `model.vey` file and check that **Veyra** appears in the status bar.

To check highlighting, open `examples/gpt.vey`. The grammar recognizes text and model operations such as `encode`, `embedding`, `causal_attention` and `token_loss`. Your theme controls the colors.

## Try a snippet

Type `train` and select **Train a linear model** in the suggestions. Press Tab to move through the fields. The defaults fit a slope of 3. The shorter snippets are `fn`, `param`, `for` and `step`.

To remove the extension, delete the copied folder and reload the window.
