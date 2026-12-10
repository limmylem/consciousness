import { APP_NAME, CHIPS_LABEL } from '../../config/app';
import { Notice, Page } from '../../components/ui';

/**
 * PLACEHOLDER legal text. It has not been reviewed by a lawyer and must be
 * replaced before launch (see docs/LAUNCH.md).
 */
export default function Legal({ which }: { which: string }) {
  const privacy = which === 'privacy';
  return (
    <Page title={privacy ? 'Privacy' : 'Terms of use'}>
      <Notice tone="warn">
        Draft placeholder. This text has not had legal review and is not final.
      </Notice>
      {privacy ? (
        <article className="card prose-lesson space-y-3">
          <h2>What is stored</h2>
          <p>
            Your settings and training progress are stored on this device only, in your browser's
            IndexedDB. Nothing is sent to a server. There are no accounts, analytics or advertising
            trackers.
          </p>
          <h2>Your control</h2>
          <p>
            Settings lets you export everything as a file, import it on another device, or delete it
            all.
          </p>
          <h2>Age</h2>
          <p>
            Your stated region and the time you confirmed your age are stored locally to show the
            right age limit and support services.
          </p>
        </article>
      ) : (
        <article className="card prose-lesson space-y-3">
          <h2>What {APP_NAME} is</h2>
          <p>
            An education and training tool for blackjack basic strategy and card counting. All play
            uses {CHIPS_LABEL}, which have no value, cannot be bought with money and cannot be
            exchanged for anything.
          </p>
          <h2>No gambling</h2>
          <p>
            The app offers no real-money play and does not link to gambling operators. Any paid
            features are charged as a fixed price for training content and are never based on
            winnings.
          </p>
          <h2>No promise of results</h2>
          <p>
            Card counting gives at best a small edge under good rules, with large swings. Results at
            a real table can be negative for long periods. Casinos may limit or refuse play. Nothing
            here is financial advice.
          </p>
          <h2>Age and local law</h2>
          <p>
            You must be over the gambling age for your region to use the app, and you are
            responsible for following local law.
          </p>
          <h2>Not for use at a table</h2>
          <p>
            Use of electronic devices to help play at a real table is illegal in many places. The
            app is not designed for that use and must not be used that way.
          </p>
        </article>
      )}
    </Page>
  );
}
