import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import '@fontsource-variable/inter';
import '@fontsource/instrument-serif/400.css';
import '@fontsource/instrument-serif/400-italic.css';
import { initializeTheme } from './hooks/useTheme';
import App from './App';
import './styles.css';

initializeTheme();
createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>);
